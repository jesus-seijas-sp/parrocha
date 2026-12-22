// Persistent worker pool: parallel_for without creating threads per call (thread start-up dominated pages with
// thousands of small parallel shadings). Calls from inside a worker, or nested calls, run inline.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "base.hpp"

namespace parrocha {

class Pool {
public:
    static Pool &get() {
        static Pool p;
        return p;
    }
    // Runs f(i) for i in [0, n), at most `width` workers (the caller included). Returns when all are done.
    void parallel_for(int n, const std::function<void(int)> &f, int width = 1 << 30) {
        if (n <= 0) return;
        if (n == 1 || in_worker() || busy_.exchange(true)) {  // nested or concurrent use: inline
            for (int i = 0; i < n; i++) f(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &f;
            n_ = n;
            next_.store(0);
            done_.store(0);
            active_ = std::min<int>(std::min<int>(width, int(workers_.size()) + 1), n) - 1;
            gen_++;
        }
        cv_.notify_all();
        work(f, n);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return done_.load() >= n_ && joined_ == 0; });
        job_ = nullptr;
        busy_.store(false);
    }

    // Whether a parallel_for from here would get the workers (not nested in a worker, no other job running).
    bool idle() { return !in_worker() && !busy_.load(); }

private:
    Pool() {
        unsigned k = std::max(1u, std::min(32u, cpu_count())) - 1;
        for (unsigned i = 0; i < k; i++) workers_.emplace_back([this, i] { loop(int(i)); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto &t : workers_) t.join();
    }
    static bool &in_worker() {
        thread_local bool w = false;
        return w;
    }
    void work(const std::function<void(int)> &f, int n) {
        for (int i; (i = next_.fetch_add(1)) < n;) {
            f(i);
            done_.fetch_add(1);
        }
    }
    void loop(int id) {
        in_worker() = true;
        tune_thread();
        // The worker's first allocation now, not in its first job: glibc gives each thread its own heap on first
        // use (an mmap and an mprotect, which hold the lock every page fault waits on), and a page's first
        // parallel job had a few workers stalled ~1 ms on it while the others waited for their items.
        // PARROCHA_NOARENAWARM: on first use.
        static const bool no_arena_warm = getenv("PARROCHA_NOARENAWARM") != nullptr;
        if (!no_arena_warm) {
            static void *volatile sink = nullptr;
            void *b = ::operator new(64);
            sink = b;
            ::operator delete(b);
            (void)sink;
        }
        u64_t seen = 0;
        for (;;) {
            const std::function<void(int)> *job;
            int n;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (id >= active_ || !job_) continue;
                job = job_;
                n = n_;
                joined_++;
            }
            work(*job, n);
            {
                std::lock_guard<std::mutex> lk(m_);
                joined_--;
            }
            done_cv_.notify_all();
        }
    }
    using u64_t = unsigned long long;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int)> *job_ = nullptr;
    int n_ = 0, active_ = 0, joined_ = 0;
    u64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> next_{0}, done_{0};
    std::atomic<bool> busy_{false};
};

}  // namespace parrocha
