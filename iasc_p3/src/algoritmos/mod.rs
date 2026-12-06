/*!
Coleção de algoritmos de procura local e otimização heurística.

Cada submódulo disponibiliza:
- A função principal de otimização, focada na eficiência de execução e retorno direto do estado final.
- Uma estrutura de estatísticas dedicada (`*Stats<E>`) que regista métricas de convergência e trajetória.
- Uma variante instrumentada (*_with_stats) que retorna o estado final em conjunto com as estatísticas recolhidas.

Algoritmos Disponibilizados:
- hill_climb: Subida de colina padrão (Steepest-Ascent Hill Climbing), selecionando deterministicamente o melhor vizinho.
- hill_climb_estocastico: Hill Climbing Estocástico, escolhendo aleatoriamente entre todos os vizinhos que melhoram o estado atual.
- hce_unico: Hill Climbing Estocástico Único (First-Choice Hill Climbing), avaliando vizinhos baralhados até encontrar a primeira melhoria.
- hill_climb_restart: Hill Climbing com Reinício Aleatório (Random-Restart Hill Climbing), executando múltiplas subidas a partir de estados iniciais distintos.
- simulated_annealing: Recozimento Simulado (Simulated Annealing), permitindo movimentos de descida com probabilidade controlada por uma função de temperatura decrescente.
*/

pub mod hce_unico;
pub mod hill_climb;
pub mod hill_climb_estocastico;
pub mod hill_climb_restart;
pub mod simulated_annealing;
