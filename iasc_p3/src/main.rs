use iasc_p3::test_apps::problema_rainha::{Algoritmos, problema_rainha};

/// Ponto de entrada da aplicação exemplo (Problema das N-Rainhas).
///
/// Para testar diferentes algoritmos ou configurações, altere os argumentos passados a
/// problema_rainha:
/// 1. algoritmo: Variante de Algoritmos a utilizar (ex.: HillClimb, HillClimbEstocastico,
///    HCEUnico, HillClimbRestart(max_reinicios), SimulatedAnnealing(f_T, t_max)).
/// 2. max_x: Número de colunas / rainhas do tabuleiro.
/// 3. max_y: Número de linhas do tabuleiro.
/// 4. mostrar_tabuleiro: true para imprimir a visualização ASCII do tabuleiro final.
/// 5. stats: true para recolher e exibir estatísticas de execução do algoritmo.
fn main() {
    problema_rainha(
        Algoritmos::SimulatedAnnealing(|t| 10.0 * 0.99_f64.powi(t.cast_signed()), 2000),
        8,
        8,
        true,
        true,
    )
}
