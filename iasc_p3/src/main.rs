use iasc_p3::test_apps::problema_rainha::{Algoritmos, problema_rainha};

fn main() {
    problema_rainha(
        Algoritmos::SimulatedAnnealing(|t| 10.0 * 0.99_f64.powi(t.cast_signed()), 2000),
        8,
        8,
        true,
        true,
    )
}
