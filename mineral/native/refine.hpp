// Local registration and spatially distributed photometric verification.
struct FinePose {
    double x = 0, y = 0, altitude = 0, score = -2;
};

struct Correspondence {
    double x, y, lon, lat, score;
};

struct Verified {
    FinePose pose;
    Candidate seed;
    std::vector<Correspondence> matches;
    double spread = 0;
    double margin = 0;
    double structure = -2;
    double evidence = -2;
    bool accepted = false;
};

double ground_width(double altitude) {
    return altitude * 1000 * camera_width * base / metres_per_degree;
}

struct Registration {
    const Image &reference;
    std::vector<float> query;
    double aspect;
    int n;

    Registration(const Image &image, const Image &target, double latitude, int sample_count):
        reference(target), query(resize(image, sample_count, sample_count)),
        aspect(1 / std::cos(latitude * pi / 180)), n(sample_count) {}

    double score(const FinePose &pose, int left, int top, int width, int height) const {
        const double d = ground_width(pose.altitude) / n;
        const double dx = d * aspect;
        const double x0 = pose.x + (left - (n - 1) * .5) * dx;
        const double y0 = pose.y + (top - (n - 1) * .5) * d;
        double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
        int count = 0;
        for (int j = 0; j < height; ++j) {
            const double y = y0 + j * d;
            for (int i = 0; i < width; ++i) {
                const float observed = query[(top + j) * n + left + i];
                const float known = reference.sample(x0 + i * dx, y);
                if (known == 0) continue;
                a += observed;
                b += known;
                aa += observed * observed;
                bb += known * known;
                ab += known * observed;
                ++count;
            }
        }
        if (count < .89 * width * height) return -2;
        const double av = aa - a * a / count, bv = bb - b * b / count;
        if (av < 9 * count || bv < 9 * count) return -2;
        return (ab - a * b / count) / std::sqrt(av * bv);
    }

    double structure_score(const FinePose &pose, const std::vector<float> &observed,
                           std::vector<float> *sampled) const {
        const double d = ground_width(pose.altitude) / n;
        const double dx = d * aspect;
        const double x0 = pose.x - (n - 1) * .5 * dx;
        const double y0 = pose.y - (n - 1) * .5 * d;
        std::vector<float> aligned(n*n);
        int valid = 0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                aligned[j*n+i] = reference.sample(x0 + i*dx, y0 + j*d);
                valid += aligned[j*n+i] > 0;
            }
        }
        if (sampled) *sampled = aligned;
        if (valid < .93*n*n) return -2;
        const auto known = detail(aligned, n);
        double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
        int count = 0;
        for (int j = 3; j < n-3; ++j) {
            for (int i = 3; i < n-3; ++i) {
                const int k = j*n+i;
                if (aligned[k] <= 0) continue;
                a += observed[k]; b += known[k];
                aa += observed[k]*observed[k]; bb += known[k]*known[k];
                ab += observed[k]*known[k];
                ++count;
            }
        }
        if (!count) return -2;
        const double av = aa - a*a/count, bv = bb - b*b/count;
        if (av < 9*count || bv < 9*count) return -2;
        return (ab - a*b/count) / std::sqrt(av*bv);
    }

    double score(const FinePose &pose) const { return score(pose, 0, 0, n, n); }
};

void maximize(const Registration &reg, FinePose &p, double step_xy, double step_alt, int radius_xy, int radius_alt) {
    const FinePose centre = p;
    p.score = reg.score(p);
    for (int k = -radius_alt; k <= radius_alt; ++k) {
        const double altitude = centre.altitude + k * step_alt;
        if (altitude < 27 || altitude > 238) continue;
        for (int j = -radius_xy; j <= radius_xy; ++j) {
            for (int i = -radius_xy; i <= radius_xy; ++i) {
                if (!i && !j && !k) continue;
                FinePose trial{centre.x + i * step_xy, centre.y + j * step_xy, altitude};
                trial.score = reg.score(trial);
                if (trial.score > p.score) p = trial;
            }
        }
    }
}

Verified refine(const Image &image, const Bank &bank, const Candidate &candidate,
                const std::filesystem::path *folder = nullptr) {
    const double x = candidate.lon * base - .5, y = (10 - candidate.lat) * base - .5;
    const double extent = ground_width(candidate.altitude * 1.30);
    const int half = std::ceil(extent * .58) + 13;
    const int left = std::floor(x) - half, top = std::floor(y) - half;
    Image area(2 * half + 2, 2 * half + 2);
    bank.read(area, left, top);
    FinePose pose{x-left, y-top, candidate.altitude};
    const int full = std::clamp(static_cast<int>(ground_width(candidate.altitude) * .8), 24, 64);
    const Registration coarse(image, area, candidate.lat, 22);
    const double step = std::clamp(ground_width(candidate.altitude) / 46, 1.0, 3.2);
    maximize(coarse, pose, step, candidate.altitude * .058, 2, 3);
    const Registration fine(image, area, candidate.lat, full);
    maximize(fine, pose, step * .40, candidate.altitude * .018, 2, 2);
    maximize(fine, pose, .35, candidate.altitude * .006, 2, 2);
    maximize(fine, pose, .12, candidate.altitude * .0025, 2, 2);

    Verified result;
    result.pose = {pose.x + left, pose.y + top, pose.altitude, pose.score};
    result.seed = candidate;
    if (pose.score < .50 || result.pose.y < -.5 || result.pose.y >= 20*base-.5) return result;
    const auto observed = detail(fine.query, full);
    std::vector<float> aligned;
    result.structure = fine.structure_score(pose, observed, folder ? &aligned : nullptr);
    if (folder) {
        trace_array(*folder, "registration-query.f32", fine.query);
        trace_array(*folder, "registration-reference.f32", aligned);
        trace_array(*folder, "intensity.u8", area.pixels);
        std::ofstream meta(*folder/"registration.json");
        meta << "{\"size\":" << full << ",\"crop_side\":" << area.width
             << ",\"left\":" << left << ",\"top\":" << top << "}\n";
        if (!meta) throw std::runtime_error("Could not write registration trace metadata");
    }
    result.evidence = .42*pose.score + .58*result.structure;
    if (result.structure < .30 || result.evidence < .53) return result;
    const int patch = std::max(7, (full * 3 / 10) | 1);
    const double spacing = ground_width(pose.altitude) / full;
    double sum_square = 0;
    unsigned quadrants = 0;
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            const int top_q = std::lround((full - patch) * iy / 4.0);
            const int left_q = std::lround((full - patch) * ix / 4.0);
            double best = -2, u = 0, v = 0;
            for (int j = -4; j <= 4; ++j) {
                for (int i = -4; i <= 4; ++i) {
                    constexpr double delta = .5;
                    const FinePose shifted{pose.x + i * delta, pose.y + j * delta, pose.altitude};
                    const double score = fine.score(shifted, left_q, top_q, patch, patch)
                                         - .014 * (i * i + j * j) * delta * delta;
                    if (score > best) {
                        best = score;
                        u = i * delta;
                        v = j * delta;
                    }
                }
            }
            const double initial = fine.score(pose, left_q, top_q, patch, patch);
            if (best < .65 || std::hypot(u, v) > 1.25 || initial < .48) continue;
            const double qx = left_q + (patch - 1) * .5, qy = top_q + (patch - 1) * .5;
            const double a = pose.x + (qx - (full-1) * .5) * spacing * fine.aspect + u;
            const double b = pose.y + (qy - (full-1) * .5) * spacing + v;
            result.matches.push_back({(qx + .5) * image.width / full - .5,
                                      (qy + .5) * image.height / full - .5,
                                      longitude((left+a+.5) / base), 10 - (top+b+.5) / base, best});
            sum_square += u*u+v*v;
            quadrants |= 1u << ((ix >= 2 ? 1 : 0) + (iy >= 2 ? 2 : 0));
        }
    }
    if (!result.matches.empty()) result.spread = std::sqrt(sum_square / result.matches.size());
    result.accepted = result.matches.size() >= 9 && std::bitset<4>(quadrants).count() >= 3;
    return result;
}

Verified verify(const Image &image, const std::string &prefix, const std::vector<Candidate> &candidates) {
    Bank bank(prefix + ".bin", base);
    Verified first, second, best_attempt;
    size_t tried = 0;
    for (const auto &trial : candidates) {
        if (trial.score < .36) continue;
        if (tried++ == 54) break;
        if (first.evidence >= .93 && trial.score < .59) continue;
        auto result = refine(image, bank, trial);
        if (result.evidence > best_attempt.evidence || best_attempt.pose.score == -2) {
            best_attempt.pose = result.pose;
            best_attempt.structure = result.structure;
            best_attempt.evidence = result.evidence;
        }
        if (!result.accepted) continue;
        if (result.pose.altitude < 38 || result.pose.altitude > 205 ||
            (result.matches.size() < 13 && result.evidence < .74)) continue;
        if (result.evidence > first.evidence) {
            second = std::move(first);
            first = std::move(result);
        } else if (result.evidence > second.evidence) {
            second = std::move(result);
        }
    }
    if (!first.accepted) return best_attempt;
    first.margin = first.evidence - std::max(0.0, second.evidence);
    first.accepted = first.margin >= .045;
    return first;
}

void json_fix(const Verified &fix) {
    std::cout << ",\"verification_score\":" << fix.pose.score
              << ",\"structure_score\":" << fix.structure << ",\"evidence\":" << fix.evidence
              << ",\"verification_margin\":" << fix.margin << ",\"pose\":";
    if (!fix.accepted) {
        std::cout << "null,\"matches\":[]";
        return;
    }
    const double lon = longitude((fix.pose.x + .5) / base);
    const double lat = 10 - (fix.pose.y + .5) / base;
    std::cout << "{\"lon\":" << lon << ",\"lat\":" << lat << ",\"altitude_km\":" << fix.pose.altitude
              << ",\"panel\":" << panel(lon, lat) << ",\"yaw_deg\":0,\"rmse_m\":"
              << fix.spread * metres_per_degree / base << "},\"matches\":[";
    for (size_t i = 0; i < fix.matches.size(); ++i) {
        if (i) std::cout << ',';
        const auto &p = fix.matches[i];
        std::cout << '[' << p.x << ',' << p.y << ',' << p.lon << ',' << p.lat << ',' << p.score << ']';
    }
    std::cout << ']';
}
