// Valid convolution of a 5x5 image with a 3x3 kernel, integer arithmetic.
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "conv_params.txt";
    std::ifstream input(path);
    if (!input) {
        std::cerr << "cannot open " << path << "\n";
        return 1;
    }
    int rows = 0, cols = 0, krows = 0, kcols = 0;
    input >> rows >> cols >> krows >> kcols;
    int image[5][5], kernel[3][3];
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col) input >> image[row][col];
    for (int row = 0; row < krows; ++row)
        for (int col = 0; col < kcols; ++col) input >> kernel[row][col];
    if (!input) {
        std::cerr << "params file is incomplete\n";
        return 1;
    }
    int out_rows = rows - krows + 1;
    int out_cols = cols - kcols + 1;
    std::printf("output %dx%d\n", out_rows, out_cols);
    for (int row = 0; row < out_rows; ++row) {
        for (int col = 0; col < out_cols; ++col) {
            int total = 0;
            for (int kr = 0; kr < krows; ++kr)
                for (int kc = 0; kc < kcols; ++kc)
                    total += image[row + kr][col + kc] * kernel[kr][kc];
            std::printf("%d%s", total, col + 1 == out_cols ? "\n" : " ");
        }
    }
    return 0;
}
