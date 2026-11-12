// Dataset loading and encoding.
//
// Storage is column-major in flat arrays so that split finding can later be
// ported to a GPU (one contiguous array per attribute type):
//   cont[c * n_rows + r]  continuous attribute c, row r   (NaN = missing)
//   cat [c * n_rows + r]  categorical attribute c, row r  (-1 = value not seen in training)
//   labels[r]             class id                         (-1 = label not seen in training)
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum class AttrType { Continuous, Categorical };

struct AttrInfo {
    std::string name;
    AttrType type = AttrType::Continuous;
    int32_t col = 0;          // column index within the cont[] or cat[] block
    int32_t file_col = 0;     // column index in the training CSV
    std::vector<std::string> categories;               // id -> name (categorical only)
    std::unordered_map<std::string, int32_t> cat_index; // name -> id
};

struct Schema {
    std::vector<AttrInfo> attrs;  // predictive attributes, in file order (label excluded)
    std::string label_name;
    int32_t label_file_col = -1;
    std::vector<std::string> classes;                    // id -> name
    std::unordered_map<std::string, int32_t> class_index; // name -> id
    int32_t num_cont = 0;
    int32_t num_cat = 0;

    int num_classes() const { return static_cast<int>(classes.size()); }
};

struct Dataset {
    size_t n_rows = 0;
    std::vector<double> cont;
    std::vector<int32_t> cat;
    std::vector<int32_t> labels;

    const double* cont_col(int32_t c) const { return cont.data() + static_cast<size_t>(c) * n_rows; }
    const int32_t* cat_col(int32_t c) const { return cat.data() + static_cast<size_t>(c) * n_rows; }
};

struct LoadOptions {
    std::string label_col;                    // column name or 0-based index; empty = last column
    std::vector<std::string> force_categorical; // column names
};

// True for the tokens treated as missing when inferring/parsing continuous values.
bool is_missing_token(const std::string& s);

// Load the training set: infer the schema (attribute types, category and class
// encodings) and encode the data. Throws std::runtime_error on bad input.
Schema load_training(const std::string& path, const LoadOptions& opts, Dataset& out);

// Load another file (e.g. a test set) using an existing training schema.
// Columns are matched by header name. Categories / classes not seen in
// training are encoded as -1.
Dataset load_with_schema(const std::string& path, const Schema& schema);
