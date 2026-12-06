/*!
Biblioteca de Procura Local e Otimização (Local Search).

Implementação de uma arquitetura modular de algoritmos de procura local e otimização heurística
em espaço de estados para resolução de problemas de satisfação de restrições e otimização combinatória
em Rust.

Fundamentação Teórica:

Ao contrário dos algoritmos de procura sistemática (como procura em largura, profundidade ou A*),
que mantêm um ou mais caminhos desde o estado inicial até ao objetivo, os algoritmos de procura local
operam mantendo apenas um único estado corrente (ou um conjunto reduzido) e movendo-se iterativamente
para estados vizinhos no espaço de estados.

Principais conceitos e características:
- Espaço de Estados e Vizinhança: Cada estado s representa uma configuração candidata completa do problema.
  A função de geração de sucessores define a topologia de vizinhança N(s) acessível a partir de s.
- Função Objetivo / Avaliação f(s): Mede a qualidade ou adequação de um estado. Por convenção desta biblioteca,
  os algoritmos operam por maximização de f(s) (em problemas de minimização de custo ou colisões,
  a função de avaliação retorna o simétrico do custo, i.e., f(s) = -custo(s)).
- Ótimos Locais vs. Ótimo Global: Um máximo local é um estado s* cujo valor não é superado por nenhum
  vizinho s' em N(s*), embora possa ser inferior ao máximo global do espaço de estados.
- Planícies e Cristas: Regiões do espaço de estados onde a função objetivo é constante (planícies) ou forma
  elevações estreitas difíceis de atravessar por movimentos unitários, podendo estagnar algoritmos puramente sôfregos.
- Intensificação vs. Diversificação: Estratégias como o Hill Climbing padrão privilegiam a intensificação
  (subida sôfrega imediata), enquanto variantes com reinício aleatório (Random-Restart) ou aceitação
  probabilística de piórias (Simulated Annealing) introduzem diversificação para escapar a ótimos locais.

Módulos da Biblioteca:
- ambiente: Abstração do problema de procura local através das traits Problema e Estado.
- algoritmos: Implementações dos algoritmos de procura local (hill_climb, hill_climb_estocastico,
  hce_unico, hill_climb_restart, simulated_annealing) e respetivas variantes instrumentadas com recolha
  de estatísticas (*_with_stats).
- test_apps: Aplicações de demonstração e validação experimental, incluindo o Problema das N-Rainhas (problema_rainha).
*/

pub mod algoritmos;
pub mod ambiente;
pub mod test_apps;
