// A test shim over pthread_create (LD_PRELOAD, tests/test_trajectory_host_pool.py): arm(n) lets the next n thread
// starts succeed and makes every later one throw std::bad_alloc, as the allocation of the state of a std::thread does
// when memory runs out, until disarm(); thrown() counts the starts that threw.
#include <dlfcn.h>
#include <pthread.h>

#include <new>

typedef int (*create_function)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
static volatile int armed = 0, left = 0, throws = 0;

extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attributes, void* (*start)(void*),
                              void* argument) {
    static create_function real = 0;
    if (!real) real = (create_function)dlsym(RTLD_NEXT, "pthread_create");
    if (armed && __sync_fetch_and_sub(&left, 1) <= 0) {
        __sync_fetch_and_add(&throws, 1);
        throw std::bad_alloc();
    }
    return real(thread, attributes, start, argument);
}
extern "C" void arm(int starts) {
    left = starts;
    armed = 1;
}
extern "C" void disarm(void) { armed = 0; }
extern "C" int thrown(void) { return throws; }
