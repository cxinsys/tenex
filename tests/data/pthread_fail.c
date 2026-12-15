// A test shim over pthread_create (LD_PRELOAD, tests/test_trajectory_host_pool.py): arm(n) lets the next n thread
// starts succeed and makes every later one fail with EAGAIN, as a limit on threads or processes would, until
// disarm(); failed() counts the starts that failed.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>

typedef int (*create_function)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
static volatile int armed = 0, left = 0, failures = 0;

int pthread_create(pthread_t* thread, const pthread_attr_t* attributes, void* (*start)(void*), void* argument) {
    static create_function real = 0;
    if (!real) real = (create_function)dlsym(RTLD_NEXT, "pthread_create");
    if (armed) {
        if (__sync_fetch_and_sub(&left, 1) <= 0) {
            __sync_fetch_and_add(&failures, 1);
            return EAGAIN;
        }
    }
    return real(thread, attributes, start, argument);
}

void arm(int starts) {
    left = starts;
    armed = 1;
}
void disarm(void) { armed = 0; }
int failed(void) { return failures; }
