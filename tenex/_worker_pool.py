"""The worker threads of the pools that spread work over devices or host threads. Every exception that leaves a worker,
anywhere in it, reaches the caller (run_threads), and a pool checks after the join that its workers finished every item
(WorkItems, Progress): a worker that stops early can never leave outputs at their initial values. The first error of a
worker, or an exception in the caller while it starts or joins the workers (Ctrl-C, a thread that cannot start), stops
the pool: the workers stop at their next item, and every started worker is joined before the exception goes on, so
that the cleanup of the caller (the result writer, the device memory) never runs under a worker. The executors of the
futures pools (ThreadPoolExecutor of this module) cancel their pending futures in the same case."""
import queue
import threading
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from threading import current_thread as _current_thread
from threading import main_thread as _main_thread

from tenex._device_calls import carried


def _launched(thread) -> bool:
    """Whether the system thread of ``thread`` exists: start() created it (also when an exception, such as Ctrl-C,
    left start() in its wait for the new thread), as opposed to a start that failed before it."""
    handle = getattr(thread, '_handle', None)            # (Python 3.13: the handle holds the ident at creation)
    if handle is not None and hasattr(handle, 'ident'):
        return bool(handle.ident)
    return thread.ident is not None


def _start(thread) -> None:
    """thread.start() with a Ctrl-C held until start() has returned, on the main thread: a KeyboardInterrupt inside
    start() could leave it after the system thread exists but before the thread marked itself started. On Python 3.13
    the handle of the thread knows that it exists (_launched), but on Python 3.10 to 3.12 its ident is still None then
    and run_threads could not join it. A SIGINT while start() runs is kept, and the handler of the caller runs for it
    once start() returned (default_int_handler raises KeyboardInterrupt), so the thread is in the pool and joined like
    the others. Elsewhere (a thread other than the main one, which never gets a KeyboardInterrupt, or an interpreter
    without SIGINT) start() runs as it is. So it does when the handler of SIGINT was installed outside Python
    (signal.getsignal gives None, as in a program that embeds Python): that handler stays, because the signal module
    could not put it back, and a SIGINT there never raises KeyboardInterrupt in start()."""
    import signal
    if _current_thread() is not _main_thread() or not hasattr(signal, 'SIGINT'):
        thread.start()
        return
    held = []
    try:
        previous = signal.getsignal(signal.SIGINT)
        if previous is not None:
            previous = signal.signal(signal.SIGINT, lambda signum, frame: held.append((signum, frame)))
    except (ValueError, TypeError, OSError):    # (not the main interpreter, or the handler cannot be set)
        previous = None
    if previous is None:
        thread.start()
        return
    try:
        thread.start()
    finally:
        signal.signal(signal.SIGINT, previous)
        if held:
            if callable(previous):
                previous(*held[0])              # (raises KeyboardInterrupt with the default handler)
            elif previous == signal.SIG_DFL:
                signal.raise_signal(signal.SIGINT)


def _join(thread) -> None:
    """Joins a launched thread, also one whose start() an exception left before the thread marked itself started."""
    handle = getattr(thread, '_handle', None)
    started = getattr(thread, '_started', None)
    if started is not None and not started.is_set() and handle is not None and hasattr(handle, 'join'):
        handle.join()
    else:
        thread.join()


def _join_all(threads, ended=None) -> list:
    """Joins every launched thread, again after each exception in a join (another Ctrl-C), until every one has
    ended; a thread whose start failed before its system thread existed is skipped. ``ended``: an event of each
    thread that its target sets when it returns; the join waits for it too, because a join of Python 3.10 that an
    exception interrupts can mark a running thread as ended (bpo-45274), so that the next join returns at once.
    Returns the exceptions raised in the joins."""
    raised = []
    for index, thread in enumerate(threads):
        if not _launched(thread):
            continue
        while True:
            try:
                if ended is not None:
                    ended[index].wait()
                _join(thread)
                break
            except BaseException as error:      # noqa: BLE001 (raised by run_threads after every join)
                raised.append(error)
    return raised


def _add_note(error, note) -> None:
    """BaseException.add_note (Python 3.11 on); on Python 3.10 the list __notes__ that it keeps, set by hand (the
    type, the cause and the traceback of the error stay as they are)."""
    if hasattr(error, 'add_note'):
        error.add_note(note)
        return
    notes = getattr(error, '__notes__', None)
    if not isinstance(notes, list):
        notes = []
        try:
            error.__notes__ = notes
        except (AttributeError, TypeError):
            return
    notes.append(note)


def _with_notes(first, others):
    """``first`` with a note for each of the ``others`` (the errors that it hides)."""
    for other in others:
        if other is not first:
            _add_note(first, f"(another error of the pool: {type(other).__name__}: {other})")
    return first


def run_threads(target, arguments, errors=None, stop=None):
    """Runs ``target(*args)`` for every ``args`` of ``arguments`` in a thread of its own (non-daemon) and joins them
    all. An exception that leaves a target goes into ``errors`` (a list that the targets may also fill), and an error in
    the list sets ``stop`` (a threading.Event that the targets read between their items: WorkItems.stop,
    Progress.stop), so that the other targets stop at their next item. An exception in this thread while it starts or
    joins the targets (Ctrl-C, a thread that cannot start) also sets ``stop``; every started target is then joined,
    again after another Ctrl-C, before anything is raised, so that the scope of the caller (its result writer, its
    device leases) outlives every target. The targets run under the device lease of the calling thread
    (tenex._device_calls.carried: the GPUs that its call holds, its pending GPUs taken first), so a DeviceLeaseError of
    a target, raised itself, keeps its type. Raised: a KeyboardInterrupt of this thread, else the first error of a
    target, else the exception of this thread, with the others as notes."""
    errors = [] if errors is None else errors
    stop = threading.Event() if stop is None else stop

    def run(args, ended):
        try:
            target(*args)
        except BaseException as error:      # noqa: BLE001 (raised in the caller thread)
            errors.append(error)
        finally:
            if errors:                      # (also the errors that the targets put into the list themselves)
                stop.set()
            ended.set()
    run = carried(run)                      # (the lease of the call; taken before any target starts)
    threads = []
    ended = []
    caller = []
    try:
        for args in arguments:
            ended.append(threading.Event())
            thread = threading.Thread(target=run, args=(tuple(args), ended[-1]))
            threads.append(thread)          # (before start: a thread that start() leaves is joined)
            _start(thread)                  # (a Ctrl-C inside start() is held until it returned)
        for thread in threads:
            thread.join()
    except BaseException as error:          # noqa: BLE001 (raised below, after every join)
        caller.append(error)
        while True:                         # (another Ctrl-C between these steps: once more)
            try:
                stop.set()
                caller.extend(_join_all(threads, ended))
                break
            except BaseException as again:  # noqa: BLE001
                caller.append(again)
    if caller:
        interrupts = [error for error in caller if isinstance(error, KeyboardInterrupt)]
        first = interrupts[0] if interrupts else errors[0] if errors else caller[0]
        raise _with_notes(first, caller + errors)
    if errors:
        raise _with_notes(errors[0], errors)


class WorkItems:
    """The items of a pool. A worker takes one (take: None when none is left, or when the pool stops), may put pieces of
    it back (put), and marks each item that it finished, or replaced by its pieces (finish). check raises when an item
    was neither. ``stop`` is the event of run_threads for this pool."""

    def __init__(self, items=()):
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._open = 0
        self._total = 0
        self.stop = threading.Event()
        for item in items:
            self.put(item)

    def put(self, item):
        with self._lock:
            self._open += 1
            self._total += 1
        self._queue.put(item)

    def take(self):
        if self.stop.is_set():
            return None
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def finish(self):
        with self._lock:
            self._open -= 1

    def qsize(self):
        return self._queue.qsize()

    def check(self, pool):
        """Raises when an item of the pool was not finished (after the join, when no worker raised)."""
        if self._open:
            raise RuntimeError(f"{pool}: {self._open} of {self._total} work items were not finished, and no worker "
                               f"raised an error")


class Progress:
    """The units that the workers of a pool with fixed assignments finished (add); check raises when that is not
    ``total``. The workers stop between their units when ``stop`` (the event of run_threads for this pool) is set
    (running)."""

    def __init__(self, total):
        self.total = int(total)
        self._done = 0
        self._lock = threading.Lock()
        self.stop = threading.Event()

    def add(self, count=1):
        with self._lock:
            self._done += int(count)

    def running(self) -> bool:
        """Whether the workers go on with their next unit (no worker error, no exception in the caller)."""
        return not self.stop.is_set()

    def check(self, pool):
        """Raises when the workers finished another number of units than the total (after the join)."""
        if self._done != self.total:
            raise RuntimeError(f"{pool}: the workers finished {self._done} of {self.total} work units, and none "
                               f"raised an error")


class ThreadPoolExecutor(_ThreadPoolExecutor):
    """concurrent.futures.ThreadPoolExecutor whose ``with`` block, when an exception leaves it (the error of a future,
    Ctrl-C), cancels the futures that have not started and joins the running ones before the exception goes on (the
    standard one runs every pending future first). The join goes on after another Ctrl-C until every worker has
    ended; then the exception of the block goes on, or else the first KeyboardInterrupt of the join."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # (the futures that have not finished: __exit__ waits for those that ran; a finished one leaves the set, so
        # that an executor that lives for the whole process, such as that of the Gaussian result writer, does not keep
        # every future it ran)
        self._tenex_pending = set()
        self._tenex_lock = threading.Lock()

    def _tenex_done(self, future):
        with self._tenex_lock:
            self._tenex_pending.discard(future)

    def submit(self, *args, **kwargs):
        future = super().submit(*args, **kwargs)
        with self._tenex_lock:
            self._tenex_pending.add(future)
        future.add_done_callback(self._tenex_done)     # (at once when it already finished)
        return future

    def __exit__(self, exc_type, exc_value, traceback):
        # (the join again after each exception in it, such as a second Ctrl-C, until every worker has ended; then a
        # wait for every future that ran, because a join of Python 3.10 that an exception interrupts can return
        # early: bpo-45274)
        from concurrent.futures import wait
        cancel = exc_type is not None
        raised = []
        while True:
            try:
                self.shutdown(wait=True, cancel_futures=cancel)
                # (a future that shutdown cancelled stays CANCELLED, which wait() does not count as done)
                with self._tenex_lock:
                    pending = list(self._tenex_pending)
                wait([future for future in pending if not future.cancelled()])
                break
            except BaseException as error:      # noqa: BLE001 (raised after the join)
                raised.append(error)
                cancel = True
        interrupts = [error for error in raised if isinstance(error, KeyboardInterrupt)]
        if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
            return False                        # (the first Ctrl-C, that of the block)
        if interrupts:
            raise _with_notes(interrupts[0], raised + ([exc_value] if exc_value is not None else []))
        if raised and exc_type is None:
            raise _with_notes(raised[0], raised)
        return False
