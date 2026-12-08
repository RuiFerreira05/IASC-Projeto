use iasc_p3::{algoritmos::Algoritmos, test_apps::problema_dungeon::problema_dungeon};

fn main() {
    problema_dungeon(
        Algoritmos::SimulatedAnnealing(|t| 25.0 * 0.995_f64.powi(t.cast_signed()), 3000),
        80,
        40,
        30,
        true,
        true,
    );
}
