// Dense forward pass for the 2-2-1 network in params.txt.
// Reads: 2 2 1, w1 row-major (4), b1 (2), w2 (2), b2 (1), x (2), expected output.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "params.txt";
    std::ifstream input(path);
    if (!input) {
        std::cerr << "cannot open " << path << "\n";
        return 1;
    }
    int in = 0, hidden = 0, out = 0;
    input >> in >> hidden >> out;
    double w1[2][2], b1[2], w2[2][1], b2[1], x[2], expected;
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 2; ++col) input >> w1[row][col];
    for (int i = 0; i < 2; ++i) input >> b1[i];
    for (int i = 0; i < 2; ++i) input >> w2[i][0];
    input >> b2[0];
    for (int i = 0; i < 2; ++i) input >> x[i];
    input >> expected;
    if (!input) {
        std::cerr << "params file is incomplete\n";
        return 1;
    }

    double hidden_value[2];
    for (int unit = 0; unit < 2; ++unit) {
        double linear = b1[unit];
        for (int feature = 0; feature < 2; ++feature) linear += w1[feature][unit] * x[feature];
        hidden_value[unit] = linear > 0.0 ? linear : 0.0;
    }
    double output_linear = b2[0];
    for (int unit = 0; unit < 2; ++unit) output_linear += w2[unit][0] * hidden_value[unit];
    double output = 1.0 / (1.0 + std::exp(-output_linear));

    std::printf("in %d hidden %d out %d\n", in, hidden, out);
    std::printf("hidden %.17g %.17g\n", hidden_value[0], hidden_value[1]);
    std::printf("output %.17g\n", output);
    std::printf("expected %.17g\n", expected);
    std::printf("difference %.3e\n", std::fabs(output - expected));
    return std::fabs(output - expected) < 1e-12 ? 0 : 2;
}
