#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

struct Point {
    double x;
    double y;
};

using Hull = std::vector<Point>;

bool lexicographic_less(const Point& a, const Point& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

long double cross(const Point& a, const Point& b, const Point& c) {
    const long double ab_x = static_cast<long double>(b.x) - a.x;
    const long double ab_y = static_cast<long double>(b.y) - a.y;
    const long double ac_x = static_cast<long double>(c.x) - a.x;
    const long double ac_y = static_cast<long double>(c.y) - a.y;
    return ab_x * ac_y - ab_y * ac_x;
}

long double squared_distance(const Point& a, const Point& b) {
    const long double dx = static_cast<long double>(a.x) - b.x;
    const long double dy = static_cast<long double>(a.y) - b.y;
    return dx * dx + dy * dy;
}

std::size_t next_index(std::size_t i, std::size_t size) {
    return (i + 1) % size;
}

std::size_t previous_index(std::size_t i, std::size_t size) {
    return (i + size - 1) % size;
}

Hull base_hull(const Hull& points, std::size_t begin, std::size_t end) {
    Hull hull(points.begin() + begin, points.begin() + end);
    if (hull.size() == 3) {
        const long double turn = cross(hull[0], hull[1], hull[2]);
        if (turn == 0) {
            hull.erase(hull.begin() + 1);
        } else if (turn < 0) {
            std::swap(hull[1], hull[2]);
        }
    }
    return hull;
}

struct Tangent {
    std::size_t left;
    std::size_t right;
};

std::size_t extreme_vertex(const Hull& hull, bool rightmost, bool upper) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < hull.size(); ++i) {
        const bool better_x = rightmost ? hull[i].x > hull[best].x
                                        : hull[i].x < hull[best].x;
        const bool better_y = upper ? hull[i].y > hull[best].y
                                    : hull[i].y < hull[best].y;
        if (better_x || (hull[i].x == hull[best].x && better_y)) {
            best = i;
        }
    }
    return best;
}

Tangent find_tangent(const Hull& left, const Hull& right, bool upper) {
    Tangent tangent{extreme_vertex(left, true, upper),
                    extreme_vertex(right, false, upper)};

    bool changed;
    do {
        changed = false;
        while (true) {
            const std::size_t candidate = upper
                ? next_index(tangent.left, left.size())
                : previous_index(tangent.left, left.size());
            const long double turn = cross(left[tangent.left], // 
                                            right[tangent.right], left[candidate]);
            const bool wrong_side = upper ? turn > 0 : turn < 0;
            const bool farther = turn == 0 // коллинеарность
                && squared_distance(left[candidate], right[tangent.right])
                   > squared_distance(left[tangent.left], right[tangent.right]);
            if (!wrong_side && !farther) {
                break;
            }
            tangent.left = candidate;
            changed = true;
        }

        while (true) {
            const std::size_t candidate = upper
                ? previous_index(tangent.right, right.size())
                : next_index(tangent.right, right.size());
            const long double turn = cross(left[tangent.left],
                                            right[tangent.right], right[candidate]);
            const bool wrong_side = upper ? turn > 0 : turn < 0;
            const bool farther = turn == 0
                && squared_distance(right[candidate], left[tangent.left])
                   > squared_distance(right[tangent.right], left[tangent.left]);
            if (!wrong_side && !farther) {
                break;
            }
            tangent.right = candidate;
            changed = true;
        }
    } while (changed);

    return tangent;
}

void append_arc(Hull& result, const Hull& hull,
                std::size_t begin, std::size_t end) {
    std::size_t i = begin;
    while (true) {
        result.push_back(hull[i]);
        if (i == end) {
            break;
        }
        i = next_index(i, hull.size());
    }
}

Hull merge_hulls(const Hull& left, const Hull& right) {
    if (left.empty()) {
        return right;
    }
    if (right.empty()) {
        return left;
    }

    const Tangent upper = find_tangent(left, right, true);
    const Tangent lower = find_tangent(left, right, false);

    Hull result;
    result.reserve(left.size() + right.size());
    append_arc(result, right, lower.right, upper.right);
    append_arc(result, left, upper.left, lower.left);
    return result;
}

Hull build_hull(const Hull& points, std::size_t begin, std::size_t end,
                bool parallel, std::size_t task_cutoff) {
    if (end - begin <= 3) {
        return base_hull(points, begin, end);
    }

    const std::size_t mid = begin + (end - begin) / 2;
    Hull left_hull;
    Hull right_hull;
    if (parallel && end - begin >= task_cutoff) {
        #pragma omp task shared(points, left_hull) firstprivate(begin, mid, task_cutoff)
        {
            left_hull = build_hull(points, begin, mid, true, task_cutoff);
        }

        #pragma omp task shared(points, right_hull) firstprivate(mid, end, task_cutoff)
        {
            right_hull = build_hull(points, mid, end, true, task_cutoff);
        }

        #pragma omp taskwait
    } else {
        left_hull = build_hull(points, begin, mid, false, task_cutoff);
        right_hull = build_hull(points, mid, end, false, task_cutoff);
    }

    return merge_hulls(left_hull, right_hull);
}

int main(int argc, char** argv) {
    try {
        bool parallel = true;
        int threads = omp_get_max_threads();
        std::size_t task_cutoff = 10000;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--sequential") {
                parallel = false;
            } else if (option == "--threads" && i + 1 < argc) {
                threads = std::stoi(argv[++i]);
            } else if (option == "--task-cutoff" && i + 1 < argc) {
                task_cutoff = static_cast<std::size_t>(std::stoi(argv[++i]));
                if (task_cutoff < 4) {
                    throw std::invalid_argument("Task cutoff must be at least 4.");
                }
            } else if (option == "--help") {
                std::cout << "Usage: hull [--sequential] [--threads p] "
                             "[--task-cutoff n] < points.txt > hull.txt\n";
                return 0;
            } else {
                throw std::invalid_argument("Unknown or incomplete option: " + option);
            }
        }

        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::int64_t input_size = 0;
        if (!(std::cin >> input_size) || input_size <= 0 || input_size > 100000000) {
            throw std::invalid_argument("N must be between 1 and 100000000.");
        }

        Hull points(static_cast<std::size_t>(input_size));
        for (Point& point : points) {
            if (!(std::cin >> point.x >> point.y)
                || !std::isfinite(point.x) || !std::isfinite(point.y)) {
                throw std::invalid_argument("Expected N pairs of finite coordinates.");
            }
        }

        omp_set_dynamic(0);
        const double sort_start = omp_get_wtime();
        std::sort(points.begin(), points.end(), lexicographic_less);
        points.erase(std::unique(points.begin(), points.end(),
                     [](const Point& a, const Point& b) {
                         return a.x == b.x && a.y == b.y;
                     }), points.end());
        const double sort_seconds = omp_get_wtime() - sort_start;

        Hull hull;
        const double build_start = omp_get_wtime();
        if (parallel) {
            #pragma omp parallel num_threads(threads)
            {
                #pragma omp single
                {
                    hull = build_hull(points, 0, points.size(), true, task_cutoff);
                }
            }
        } else {
            hull = build_hull(points, 0, points.size(), false, task_cutoff);
        }
        const double build_seconds = omp_get_wtime() - build_start;

        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << hull.size() << '\n';
        for (const Point& point : hull) {
            std::cout << point.x << ' ' << point.y << '\n';
        }
        std::cerr << std::setprecision(9)
                  << "Mode: " << (parallel ? "parallel" : "sequential") << '\n'
                  << "Requested threads: " << (parallel ? threads : 1) << '\n'
                  << "Task cutoff: " << task_cutoff << '\n'
                  << "Sort (s): " << sort_seconds << '\n'
                  << "Build (s): " << build_seconds << '\n'
                  << "Total compute (s): " << sort_seconds + build_seconds << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
