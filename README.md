# RookChess (Rust, UCI)

    cargo build --release
    target/release/rookchess        (rookchess.exe on Windows)

Add it to Cute Chess: Tools > Settings > Engines > "+" > point "Command" at the
executable, protocol UCI. Quick manual test: run it and type
    uci / isready / position startpos moves e2e4 / go movetime 1000
