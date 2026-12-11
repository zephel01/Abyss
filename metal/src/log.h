// log.h - ABYSS_LOG (docs/metal/LOG.ja.md): records on stderr, one a line,
//   abyss-metal: log <kind> key=value key=value ...
// a value with a space, '"', '=' or '\' (or empty) in "...", '"' and '\' escaped with '\'.  Level 0 (the default)
// prints nothing; 1 the reports (system / engine / model / memory / req / error / exit); 2 adds ub / mtp.  Never the
// prompt's or the answer's text; the home folder in a path is "~".
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace abyss {

inline int log_level() {
    static const int v = [] {
        const char *s = getenv("ABYSS_LOG");
        return s ? std::max(0, std::min(2, atoi(s))) : 0;
    }();
    return v;
}

// the home folder at a path's start as "~"
inline std::string log_path(const std::string &p) {
    const char *h = getenv("HOME");
    if (!h || !*h) return p;
    const std::string home(h);
    if (p.compare(0, home.size(), home) == 0 && (p.size() == home.size() || p[home.size()] == '/'))
        return "~" + p.substr(home.size());
    return p;
}

class LogLine {
public:
    explicit LogLine(const char *kind) : s_(std::string("abyss-metal: log ") + kind) {}
    LogLine &kv(const char *k, const std::string &v) {
        s_ += ' ';
        s_ += k;
        s_ += '=';
        bool q = v.empty();
        for (char c : v) q |= c == ' ' || c == '"' || c == '=' || c == '\\' || c == '\t';
        if (!q) {
            s_ += v;
            return *this;
        }
        s_ += '"';
        for (char c : v) {
            if (c == '"' || c == '\\') s_ += '\\';
            s_ += c == '\n' || c == '\t' ? ' ' : c;
        }
        s_ += '"';
        return *this;
    }
    LogLine &kv(const char *k, const char *v) { return kv(k, std::string(v ? v : "")); }
    LogLine &kv(const char *k, long long v) { return kv(k, std::to_string(v)); }
    LogLine &kv(const char *k, int v) { return kv(k, (long long) v); }
    LogLine &kv(const char *k, unsigned long long v) { return kv(k, std::to_string(v)); }
    LogLine &kv(const char *k, long v) { return kv(k, (long long) v); }
    LogLine &kv(const char *k, unsigned long v) { return kv(k, (unsigned long long) v); }
    LogLine &kv(const char *k, bool v) { return kv(k, v ? 1 : 0); }
    LogLine &kv(const char *k, double v, int prec = 1) {
        char b[64];
        snprintf(b, sizeof b, "%.*f", prec, v);
        return kv(k, std::string(b));
    }
    void emit() const { fprintf(stderr, "%s\n", s_.c_str()); }

private:
    std::string s_;
};

}  // namespace abyss
