#include "dataset.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

// Split one CSV line. Supports double-quoted fields with embedded commas and "" escapes.
std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; }
                else in_quotes = false;
            } else {
                cur += c;
            }
        } else if (c == '"') {
            in_quotes = true;
        } else if (c == ',') {
            out.push_back(trim(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    out.push_back(trim(cur));
    return out;
}

struct RawCsv {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;
};

RawCsv read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    RawCsv csv;
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (trim(line).empty()) continue;
        auto fields = split_csv_line(line);
        if (csv.header.empty()) {
            csv.header = std::move(fields);
            continue;
        }
        if (fields.size() != csv.header.size()) {
            std::ostringstream msg;
            msg << path << ":" << line_no << ": expected " << csv.header.size()
                << " fields, got " << fields.size();
            throw std::runtime_error(msg.str());
        }
        csv.rows.push_back(std::move(fields));
    }
    if (csv.header.empty()) throw std::runtime_error("empty file (no header): " + path);
    return csv;
}

bool parse_number(const std::string& s, double& v) {
    if (s.empty()) return false;
    const char* begin = s.c_str();
    char* end = nullptr;
    errno = 0;
    v = std::strtod(begin, &end);
    if (end != begin + s.size() || errno == ERANGE) return false;
    return std::isfinite(v);
}

int find_column(const std::vector<std::string>& header, const std::string& name) {
    for (size_t i = 0; i < header.size(); ++i)
        if (header[i] == name) return static_cast<int>(i);
    return -1;
}

}  // namespace

bool is_missing_token(const std::string& s) { return s.empty() || s == "?"; }

Schema load_training(const std::string& path, const LoadOptions& opts, Dataset& out) {
    RawCsv csv = read_csv(path);
    const size_t ncols = csv.header.size();
    if (ncols < 2) throw std::runtime_error("need at least one attribute column and one label column");
    if (csv.rows.empty()) throw std::runtime_error("no data rows in " + path);

    Schema schema;
    // Resolve the label column: by name first, then as a 0-based index.
    int label_col = static_cast<int>(ncols) - 1;
    if (!opts.label_col.empty()) {
        label_col = find_column(csv.header, opts.label_col);
        if (label_col < 0) {
            double idx;
            if (parse_number(opts.label_col, idx) && idx >= 0 && idx < static_cast<double>(ncols) &&
                idx == std::floor(idx))
                label_col = static_cast<int>(idx);
            else
                throw std::runtime_error("--label-col: no column named or indexed '" + opts.label_col + "'");
        }
    }
    schema.label_file_col = label_col;
    schema.label_name = csv.header[label_col];

    for (const auto& name : opts.force_categorical) {
        int c = find_column(csv.header, name);
        if (c < 0) throw std::runtime_error("--categorical: no column named '" + name + "'");
    }

    // Infer attribute types.
    for (size_t c = 0; c < ncols; ++c) {
        if (static_cast<int>(c) == label_col) continue;
        AttrInfo a;
        a.name = csv.header[c];
        a.file_col = static_cast<int32_t>(c);
        bool forced = std::find(opts.force_categorical.begin(), opts.force_categorical.end(), a.name) !=
                      opts.force_categorical.end();
        bool numeric = true;
        if (!forced) {
            double v;
            for (const auto& row : csv.rows) {
                const std::string& s = row[c];
                if (is_missing_token(s)) continue;
                if (!parse_number(s, v)) { numeric = false; break; }
            }
        }
        if (forced || !numeric) {
            a.type = AttrType::Categorical;
            a.col = schema.num_cat++;
            // Category ids are assigned in sorted name order so the encoding does
            // not depend on row order. "?" (and "") is an ordinary category here.
            std::set<std::string> values;
            for (const auto& row : csv.rows) values.insert(row[c]);
            for (const auto& v : values) {
                a.cat_index[v] = static_cast<int32_t>(a.categories.size());
                a.categories.push_back(v);
            }
        } else {
            a.type = AttrType::Continuous;
            a.col = schema.num_cont++;
        }
        schema.attrs.push_back(std::move(a));
    }

    // Class labels, also sorted by name.
    {
        std::set<std::string> values;
        for (const auto& row : csv.rows) values.insert(row[label_col]);
        for (const auto& v : values) {
            schema.class_index[v] = static_cast<int32_t>(schema.classes.size());
            schema.classes.push_back(v);
        }
    }

    out = load_with_schema(path, schema);
    return schema;
}

Dataset load_with_schema(const std::string& path, const Schema& schema) {
    RawCsv csv = read_csv(path);
    Dataset d;
    d.n_rows = csv.rows.size();
    const size_t n = d.n_rows;

    // Map schema columns to this file's columns by header name.
    std::vector<int> file_col(schema.attrs.size());
    for (size_t a = 0; a < schema.attrs.size(); ++a) {
        file_col[a] = find_column(csv.header, schema.attrs[a].name);
        if (file_col[a] < 0)
            throw std::runtime_error(path + ": missing attribute column '" + schema.attrs[a].name + "'");
    }
    int label_col = find_column(csv.header, schema.label_name);
    if (label_col < 0) throw std::runtime_error(path + ": missing label column '" + schema.label_name + "'");

    d.cont.assign(static_cast<size_t>(schema.num_cont) * n, std::numeric_limits<double>::quiet_NaN());
    d.cat.assign(static_cast<size_t>(schema.num_cat) * n, -1);
    d.labels.assign(n, -1);

    for (size_t a = 0; a < schema.attrs.size(); ++a) {
        const AttrInfo& info = schema.attrs[a];
        const int fc = file_col[a];
        if (info.type == AttrType::Continuous) {
            double* col = d.cont.data() + static_cast<size_t>(info.col) * n;
            for (size_t r = 0; r < n; ++r) {
                const std::string& s = csv.rows[r][fc];
                if (is_missing_token(s)) continue;  // stays NaN
                double v;
                if (!parse_number(s, v))
                    throw std::runtime_error(path + ": row " + std::to_string(r + 2) + ": attribute '" +
                                             info.name + "' is continuous but value '" + s +
                                             "' is not a number");
                col[r] = v;
            }
        } else {
            int32_t* col = d.cat.data() + static_cast<size_t>(info.col) * n;
            for (size_t r = 0; r < n; ++r) {
                auto it = info.cat_index.find(csv.rows[r][fc]);
                col[r] = (it == info.cat_index.end()) ? -1 : it->second;
            }
        }
    }
    for (size_t r = 0; r < n; ++r) {
        auto it = schema.class_index.find(csv.rows[r][label_col]);
        d.labels[r] = (it == schema.class_index.end()) ? -1 : it->second;
    }
    return d;
}
