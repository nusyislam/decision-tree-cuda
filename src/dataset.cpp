#include "dataset.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>

// The loader streams the file and never keeps a parsed copy of it in memory.
// Peak memory is the encoded arrays plus a hash map of distinct category
// strings per categorical column.
//   load_training: pass 1 infers types and counts rows; pass 2 encodes.
//   load_with_schema: pass 1 counts rows; pass 2 encodes.

namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

bool is_blank(const std::string& s) {
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    return true;
}

// Split one CSV line into `out` (reusing its strings' capacity). Supports
// double-quoted fields with embedded commas and "" escapes; fields are trimmed.
void split_csv_line(const std::string& line, std::vector<std::string>& out, size_t& nfields) {
    nfields = 0;
    auto next = [&]() -> std::string& {
        if (nfields == out.size()) out.emplace_back();
        std::string& f = out[nfields++];
        f.clear();
        return f;
    };
    std::string* cur = &next();
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { *cur += '"'; ++i; }
                else in_quotes = false;
            } else {
                *cur += c;
            }
        } else if (c == '"') {
            in_quotes = true;
        } else if (c == ',') {
            *cur = trim(*cur);
            cur = &next();
        } else {
            *cur += c;
        }
    }
    *cur = trim(*cur);
}

// Stream the records of a CSV file. `on_header` gets the header; `on_row` gets each
// data row (fields, data row index). Throws on a field-count mismatch or empty file.
void for_each_record(const std::string& path,
                     const std::function<void(const std::vector<std::string>&)>& on_header,
                     const std::function<void(const std::vector<std::string>&, size_t)>& on_row) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::string line;
    std::vector<std::string> fields;
    size_t nfields = 0, ncols = 0, line_no = 0, row = 0;
    bool have_header = false;
    while (std::getline(in, line)) {
        ++line_no;
        if (is_blank(line)) continue;
        split_csv_line(line, fields, nfields);
        if (!have_header) {
            have_header = true;
            ncols = nfields;
            fields.resize(nfields);
            on_header(fields);
            continue;
        }
        if (nfields != ncols) {
            std::ostringstream msg;
            msg << path << ":" << line_no << ": expected " << ncols << " fields, got " << nfields;
            throw std::runtime_error(msg.str());
        }
        fields.resize(nfields);  // no-op once all rows have ncols fields
        on_row(fields, row++);
    }
    if (!have_header) throw std::runtime_error("empty file (no header): " + path);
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

// Provisional ids in first-seen order; finish() sorts the names and returns the
// provisional -> sorted id map so encodings do not depend on row order.
struct Encoder {
    std::unordered_map<std::string, int32_t> index;
    std::vector<std::string> names;
    int32_t id(const std::string& s) {
        auto it = index.find(s);
        if (it != index.end()) return it->second;
        int32_t v = static_cast<int32_t>(names.size());
        index.emplace(s, v);
        names.push_back(s);
        return v;
    }
    std::vector<int32_t> finish(std::vector<std::string>& sorted, std::unordered_map<std::string, int32_t>& sorted_index) {
        sorted = names;
        std::sort(sorted.begin(), sorted.end());
        sorted_index.clear();
        for (size_t i = 0; i < sorted.size(); ++i) sorted_index[sorted[i]] = static_cast<int32_t>(i);
        std::vector<int32_t> remap(names.size());
        for (size_t i = 0; i < names.size(); ++i) remap[i] = sorted_index[names[i]];
        return remap;
    }
};

}  // namespace

bool is_missing_token(const std::string& s) { return s.empty() || s == "?"; }

Schema load_training(const std::string& path, const LoadOptions& opts, Dataset& out) {
    // ---- pass 1: header, row count, numeric check per column ----
    std::vector<std::string> header;
    std::vector<uint8_t> numeric;
    size_t n = 0;
    for_each_record(
        path, [&](const std::vector<std::string>& h) { header = h; numeric.assign(h.size(), 1); },
        [&](const std::vector<std::string>& f, size_t) {
            ++n;
            double v;
            for (size_t c = 0; c < f.size(); ++c)
                if (numeric[c] && !is_missing_token(f[c]) && !parse_number(f[c], v)) numeric[c] = 0;
        });
    const size_t ncols = header.size();
    if (ncols < 2) throw std::runtime_error("need at least one attribute column and one label column");
    if (n == 0) throw std::runtime_error("no data rows in " + path);

    Schema schema;
    int label_col = static_cast<int>(ncols) - 1;
    if (!opts.label_col.empty()) {
        label_col = find_column(header, opts.label_col);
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
    schema.label_name = header[label_col];
    for (const auto& name : opts.force_categorical)
        if (find_column(header, name) < 0) throw std::runtime_error("--categorical: no column named '" + name + "'");

    for (size_t c = 0; c < ncols; ++c) {
        if (static_cast<int>(c) == label_col) continue;
        AttrInfo a;
        a.name = header[c];
        a.file_col = static_cast<int32_t>(c);
        bool forced = std::find(opts.force_categorical.begin(), opts.force_categorical.end(), a.name) !=
                      opts.force_categorical.end();
        if (forced || !numeric[c]) {
            a.type = AttrType::Categorical;
            a.col = schema.num_cat++;
        } else {
            a.type = AttrType::Continuous;
            a.col = schema.num_cont++;
        }
        schema.attrs.push_back(std::move(a));
    }

    // ---- pass 2: encode directly into the final arrays ----
    Dataset& d = out;
    d = Dataset();
    d.n_rows = n;
    d.cont.assign(static_cast<size_t>(schema.num_cont) * n, std::numeric_limits<double>::quiet_NaN());
    d.cat.assign(static_cast<size_t>(schema.num_cat) * n, -1);
    d.labels.assign(n, -1);
    std::vector<Encoder> enc(schema.num_cat);
    Encoder label_enc;
    for_each_record(
        path, [](const std::vector<std::string>&) {},
        [&](const std::vector<std::string>& f, size_t r) {
            for (const AttrInfo& a : schema.attrs) {
                const std::string& s = f[a.file_col];
                if (a.type == AttrType::Continuous) {
                    double v;
                    if (!is_missing_token(s) && parse_number(s, v)) d.cont[static_cast<size_t>(a.col) * n + r] = v;
                } else {
                    d.cat[static_cast<size_t>(a.col) * n + r] = enc[a.col].id(s);
                }
            }
            d.labels[r] = label_enc.id(f[label_col]);
        });

    // ---- remap provisional ids to sorted-name order ----
    for (AttrInfo& a : schema.attrs) {
        if (a.type != AttrType::Categorical) continue;
        std::vector<int32_t> remap = enc[a.col].finish(a.categories, a.cat_index);
        int32_t* col = d.cat.data() + static_cast<size_t>(a.col) * n;
        for (size_t r = 0; r < n; ++r) col[r] = remap[col[r]];
    }
    std::vector<int32_t> remap = label_enc.finish(schema.classes, schema.class_index);
    for (auto& y : d.labels) y = remap[y];
    return schema;
}

Dataset load_with_schema(const std::string& path, const Schema& schema) {
    // ---- pass 1: header and row count ----
    std::vector<std::string> header;
    size_t n = 0;
    for_each_record(path, [&](const std::vector<std::string>& h) { header = h; },
                    [&](const std::vector<std::string>&, size_t) { ++n; });

    std::vector<int> file_col(schema.attrs.size());
    for (size_t a = 0; a < schema.attrs.size(); ++a) {
        file_col[a] = find_column(header, schema.attrs[a].name);
        if (file_col[a] < 0)
            throw std::runtime_error(path + ": missing attribute column '" + schema.attrs[a].name + "'");
    }
    const int label_col = find_column(header, schema.label_name);
    if (label_col < 0) throw std::runtime_error(path + ": missing label column '" + schema.label_name + "'");

    // ---- pass 2: encode ----
    Dataset d;
    d.n_rows = n;
    d.cont.assign(static_cast<size_t>(schema.num_cont) * n, std::numeric_limits<double>::quiet_NaN());
    d.cat.assign(static_cast<size_t>(schema.num_cat) * n, -1);
    d.labels.assign(n, -1);
    for_each_record(
        path, [](const std::vector<std::string>&) {},
        [&](const std::vector<std::string>& f, size_t r) {
            for (size_t a = 0; a < schema.attrs.size(); ++a) {
                const AttrInfo& info = schema.attrs[a];
                const std::string& s = f[file_col[a]];
                if (info.type == AttrType::Continuous) {
                    if (is_missing_token(s)) continue;  // stays NaN
                    double v;
                    if (!parse_number(s, v))
                        throw std::runtime_error(path + ": row " + std::to_string(r + 2) + ": attribute '" +
                                                 info.name + "' is continuous but value '" + s +
                                                 "' is not a number");
                    d.cont[static_cast<size_t>(info.col) * n + r] = v;
                } else {
                    auto it = info.cat_index.find(s);
                    d.cat[static_cast<size_t>(info.col) * n + r] = (it == info.cat_index.end()) ? -1 : it->second;
                }
            }
            auto it = schema.class_index.find(f[label_col]);
            d.labels[r] = (it == schema.class_index.end()) ? -1 : it->second;
        });
    return d;
}
