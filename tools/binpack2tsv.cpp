// binpack2tsv - convert a Stockfish/nnue-pytorch .binpack into the rookchess
// training TSV:  fen <TAB> cp_white <TAB> result_white
//
// Uses nnue-pytorch's header-only reader so the binary format is never
// reimplemented. Build (see tools/README.md):
//   cl /std:c++20 /O2 /EHsc /DNDEBUG /I <nnue-pytorch>/data_loader/cpp/lib \
//      binpack2tsv.cpp /Fe:binpack2tsv.exe
//
// Usage:
//   binpack2tsv <in.binpack> <out.tsv> <maxRows> [div=208] [maxCp=2000] [quiet=1]
//
// div     Stockfish internal units per pawn; 208 matches the win_rate_model in
//         training_data_entry.h that ships with the reader. Use div=1 to emit
//         the raw internal score (for calibration).
// maxCp   drop positions whose converted |cp| exceeds this (mate scores etc.).
// quiet   1 = keep only quiet positions (not in check, not a capture/promotion),
//         matching how oldposv8 was generated.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "binpack.h"
#include "training_data_entry.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: binpack2tsv <in.binpack> <out.tsv> <maxRows> "
                     "[div=208] [maxCp=2000] [quiet=1]\n";
        return 2;
    }
    const char* inp = argv[1];
    const char* outp = argv[2];
    const long long maxRows = std::atoll(argv[3]);
    const double div = (argc > 4) ? std::atof(argv[4]) : 208.0;
    const double maxCp = (argc > 5) ? std::atof(argv[5]) : 2000.0;
    const int quiet = (argc > 6) ? std::atoi(argv[6]) : 1;

    std::ofstream out(outp, std::ios::binary);
    if (!out) {
        std::cerr << "cannot open output: " << outp << "\n";
        return 1;
    }

    binpack::CompressedTrainingDataEntryReader reader(inp);
    long long readN = 0, written = 0;
    long long skipInvalid = 0, skipCheck = 0, skipCapture = 0, skipPromo = 0,
              skipCap = 0;

    while (reader.hasNext()) {
        if (maxRows > 0 && written >= maxRows) break;
        binpack::TrainingDataEntry e;
        try {
            e = reader.next();
        } catch (const std::exception& ex) {
            std::cerr << "reader stop: " << ex.what() << "\n";
            break;
        }
        ++readN;

        if (!e.isValid()) { ++skipInvalid; continue; }
        if (quiet) {
            if (e.isInCheck()) { ++skipCheck; continue; }
            if (e.isCapturingMove()) { ++skipCapture; continue; }
            if (e.move.type == chess::MoveType::Promotion) { ++skipPromo; continue; }
        }

        const bool white = (e.pos.sideToMove() == chess::Color::White);
        double cpW = static_cast<double>(e.score) * 100.0 / div;
        if (!white) cpW = -cpW;
        if (std::fabs(cpW) > maxCp) { ++skipCap; continue; }
        const long long cp = std::llround(cpW);

        double resW;
        if (e.result > 0) resW = 1.0;
        else if (e.result < 0) resW = 0.0;
        else resW = 0.5;
        if (!white) resW = 1.0 - resW;

        out << e.pos.fen() << '\t' << cp << '\t'
            << (resW == 1.0 ? "1.0" : resW == 0.5 ? "0.5" : "0.0") << '\n';
        ++written;
    }

    out.flush();
    std::cerr << "read " << readN << "  wrote " << written
              << "  skip invalid " << skipInvalid
              << "  check " << skipCheck
              << "  capture " << skipCapture
              << "  promo " << skipPromo
              << "  |cp|>" << static_cast<long long>(maxCp) << " " << skipCap
              << "\n";
    return 0;
}
