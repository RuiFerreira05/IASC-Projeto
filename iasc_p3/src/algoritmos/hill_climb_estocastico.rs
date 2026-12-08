/*!
Implementação do algoritmo Hill Climbing Estocástico (Stochastic Hill Climbing).

Fundamentação Teórica:

Ao contrário do Hill Climbing padrão (que escolhe deterministicamente o melhor vizinho), o
Hill Climbing Estocástico seleciona aleatoriamente o próximo estado de entre todos os sucessores
que representam uma melhoria estrita em relação ao estado atual:

  N+(s) = { s' in N(s) | f(s') > f(s) }

1. Gera todos os sucessores N(s) e filtra o subconjunto melhorante N+(s).
2. Seleciona um sucessor s' em N+(s) com distribuição uniforme.
3. Repete até que N+(s) seja vazio, retornando o ótimo local encontrado.

Propriedades:
- Embora convirja geralmente mais devagar que a subida mais íngreme (steepest ascent), a escolha
  aleatória entre movimentos ascendentes permite explorar diferentes trajetórias e, em certas topologias,
  alcançar melhores ótimos locais do que a versão puramente determinista.
*/

use std::fmt;

use rand::seq::IndexedRandom;

use crate::ambiente::{Estado, Problema};

/**
Executa o algoritmo Hill Climbing Estocástico sobre o problema fornecido.

Filtra os sucessores que melhoram estritamente a avaliação atual e escolhe um deles de forma
aleatória uniforme em cada iteração. Termina quando nenhum sucessor apresenta melhoria estrita.
*/
pub fn hill_climb_estocastico<E: Estado>(problema: &impl Problema<E>) -> E {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        let sucessores = problema.sucessores(&estado);
        let sucessores_validos = sucessores
            .into_iter()
            .filter(|e| problema.avaliar(e) > valor_estado)
            .collect::<Vec<E>>();
        let novo_estado = sucessores_validos.choose(&mut rand::rng());
        match novo_estado {
            Some(e) => {
                estado = e.clone();
                valor_estado = problema.avaliar(&estado);
            }
            _ => break,
        };
    }

    return estado;
}

/**
Estrutura de estatísticas recolhidas durante a execução de hill_climb_estocastico_with_stats.
*/
#[derive(Debug, Clone)]
pub struct HCEStats<E: Estado> {
    /// Sequência ordenada de estados visitados durante a procura.
    pub seq_estados: Vec<E>,
    /// Número de sucessores válidos (com melhoria estrita) disponíveis em cada iteração.
    pub n_sucessores_validos: Vec<usize>,
}

impl<E: Estado> fmt::Display for HCEStats<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let media_validos = if self.n_sucessores_validos.is_empty() {
            0.0
        } else {
            self.n_sucessores_validos.iter().sum::<usize>() as f64
                / self.n_sucessores_validos.len() as f64
        };
        write!(
            f,
            "Stats [Hill Climb Estocástico] -> iterações: {}, média sucessores válidos: {:.2}",
            self.seq_estados.len(),
            media_validos
        )
    }
}

/**
Executa o algoritmo Hill Climbing Estocástico registando estatísticas de execução.

Apresenta comportamento idêntico a hill_climb_estocastico, retornando o tuplo
(estado_final, stats) com a trajetória de estados e a contagem de sucessores melhorantes
por iteração em HCEStats.
*/
pub fn hill_climb_estocastico_with_stats<E: Estado>(
    problema: &impl Problema<E>,
) -> (E, HCEStats<E>) {
    let mut stats = HCEStats {
        seq_estados: vec![],
        n_sucessores_validos: vec![],
    };

    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        stats.seq_estados.push(estado.clone());
        let sucessores = problema.sucessores(&estado);
        let sucessores_validos = sucessores
            .into_iter()
            .filter(|e| problema.avaliar(e) > valor_estado)
            .collect::<Vec<E>>();
        stats.n_sucessores_validos.push(sucessores_validos.len());

        let novo_estado = sucessores_validos.choose(&mut rand::rng());
        match novo_estado {
            Some(e) => {
                estado = e.clone();
                valor_estado = problema.avaliar(&estado);
            }
            _ => break,
        };
    }

    return (estado, stats);
}

#[cfg(test)]
mod hill_climb_estocastico_tests {
    use super::*;

    #[test]
    fn grelha_2d() {
        #[derive(Debug, PartialEq, Clone)]
        struct Grelha2dEstado {
            pub x: u64,
            pub y: u64,
        }
        impl Estado for Grelha2dEstado {}

        struct Grelha2d {
            pub max_x: u64,
            pub max_y: u64,
        }

        struct Grelha2dProb {
            ambiente: Grelha2d,
            meta: Grelha2dEstado,
            meta_valor: f64,
        }

        impl Problema<Grelha2dEstado> for Grelha2dProb {
            fn estado_inicial(&self) -> Grelha2dEstado {
                Grelha2dEstado {
                    x: rand::random_range(1..=self.ambiente.max_x),
                    y: rand::random_range(1..=self.ambiente.max_y),
                }
            }

            fn sucessores(&self, estado: &Grelha2dEstado) -> Vec<Grelha2dEstado> {
                let mut sucessores: Vec<Grelha2dEstado> = Vec::new();

                for x in (estado.x as i64 - 1)..=(estado.x as i64 + 1) {
                    if !(1..self.ambiente.max_x as i64).contains(&x) {
                        continue; // x out of bouds
                    }

                    for y in (estado.y as i64 - 1)..=(estado.y as i64 + 1) {
                        if !(1..self.ambiente.max_y as i64).contains(&x) {
                            continue; // y out of bounds
                        }

                        if x == estado.x as i64 && y == estado.y as i64 {
                            continue; // own state
                        }

                        sucessores.push(Grelha2dEstado {
                            x: x as u64,
                            y: y as u64,
                        });
                    }
                }

                sucessores
            }

            fn avaliar(&self, estado: &Grelha2dEstado) -> f64 {
                let dist_x = self.meta.x.abs_diff(estado.x) as f64;
                let dist_y = self.meta.y.abs_diff(estado.y) as f64;
                let dist = (dist_x.powi(2) + dist_y.powi(2)).sqrt();

                self.meta_valor - dist
            }

            fn solucao(&self, estado: &Grelha2dEstado) -> bool {
                self.meta == *estado
            }
        }

        let grelha = Grelha2d {
            max_x: 10,
            max_y: 10,
        };

        let prob = Grelha2dProb {
            ambiente: grelha,
            meta: Grelha2dEstado { x: 5, y: 5 },
            meta_valor: 10.0,
        };

        let estado_final = hill_climb_estocastico(&prob);
        assert!(prob.solucao(&estado_final));

        let (estado_final_stats, stats) = hill_climb_estocastico_with_stats(&prob);
        assert!(prob.solucao(&estado_final_stats));
        assert!(!stats.seq_estados.is_empty());
        assert_eq!(stats.n_sucessores_validos.len(), stats.seq_estados.len());
    }
}
