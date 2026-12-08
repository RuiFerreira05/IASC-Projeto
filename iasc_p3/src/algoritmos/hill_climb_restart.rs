/*!
Implementação do algoritmo Hill Climbing com Reinício Aleatório (Random-Restart Hill Climbing).

Fundamentação Teórica:

Como o Hill Climbing padrão é vulnerável a ótimos locais, uma estratégia clássica de diversificação
consiste em executar múltiplas procuras locais independentes a partir de novos estados iniciais
gerados aleatoriamente ("se à primeira não tiver sucesso, tente novamente"):

1. Executa uma subida inicial com hill_climb.
2. Durante até max_reinicios iterações:
   - Executa uma nova subida independente a partir de estado_inicial.
   - Se o estado resultante satisfizer solucao, interrompe de imediato e retorna a solução.
   - Caso contrário, guarda-o se a sua avaliação superar a do melhor estado encontrado até ao momento.
3. No final dos reinícios, retorna o melhor estado globalmente observado.

Propriedades:
- Completude Probabilística: Se cada reinício tiver probabilidade p > 0 de cair na bacia de atração
  do ótimo global, o número esperado de execuções até ao sucesso é 1/p, aproximando-se da completude
  à medida que max_reinicios aumenta.
*/

use std::fmt;

use crate::{
    algoritmos::hill_climb::{HCStats, hill_climb, hill_climb_with_stats},
    ambiente::{Estado, Problema},
};

/**
Executa o algoritmo Hill Climbing com Reinício Aleatório sobre o problema fornecido.

Realiza uma execução inicial seguida de até max_reinicios reinícios independentes de hill_climb,
parando antecipadamente caso solucao seja satisfeito. Retorna o melhor estado encontrado.
*/
pub fn hill_climb_restart<E: Estado>(problema: &impl Problema<E>, max_reinicios: u32) -> E {
    // Rust precisa do estado inicializado dado que a descrição do algoritmo nos slides contem um path onde melhor_estado pode nunca ser inicializado
    let mut melhor_estado = hill_climb(problema);
    let mut valor_melhor_estado = f64::NEG_INFINITY;

    for _ in 0..max_reinicios {
        let estado = hill_climb(problema);
        if problema.solucao(&estado) {
            melhor_estado = estado;
            break;
        } else {
            let valor_estado = problema.avaliar(&estado);
            if valor_estado > valor_melhor_estado {
                melhor_estado = estado;
                valor_melhor_estado = valor_estado;
            }
        }
    }

    return melhor_estado;
}

/**
Estrutura de estatísticas recolhidas durante a execução de hill_climb_restart_with_stats.
*/
#[derive(Debug, Clone)]
pub struct HCRStats<E: Estado> {
    /// Estatísticas individuais (HCStats) de cada execução de Hill Climbing (execução inicial mais reinícios).
    pub seq_reinicios: Vec<HCStats<E>>,
    /// Número efetivo de reinícios executados após a subida inicial (pode ser inferior a max_reinicios se uma solução for encontrada antes).
    pub n_reinicios: u32,
}

impl<E: Estado> fmt::Display for HCRStats<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let total_iter: usize = self
            .seq_reinicios
            .iter()
            .map(|s| s.seq_estados.len())
            .sum();
        let media_iter = if self.seq_reinicios.is_empty() {
            0.0
        } else {
            total_iter as f64 / self.seq_reinicios.len() as f64
        };
        write!(
            f,
            "Stats [Hill Climb Restart] -> reinícios: {}, execuções: {}, iterações totais: {} (média/exec: {:.2})",
            self.n_reinicios,
            self.seq_reinicios.len(),
            total_iter,
            media_iter
        )
    }
}

/**
Executa o algoritmo Hill Climbing com Reinício Aleatório registando estatísticas de cada reinício.

Apresenta comportamento idêntico a hill_climb_restart, retornando o tuplo (melhor_estado, stats)
com o histórico completo das subidas realizadas em HCRStats.
*/
pub fn hill_climb_restart_with_stats<E: Estado>(
    problema: &impl Problema<E>,
    max_reinicios: u32,
) -> (E, HCRStats<E>) {
    // Rust precisa do estado inicializado dado que a descrição do algoritmo nos slides contem um path onde melhor_estado pode nunca ser inicializado
    let (mut melhor_estado, initial_stats) = hill_climb_with_stats(problema);
    let mut valor_melhor_estado = f64::NEG_INFINITY;

    let mut stats = HCRStats {
        seq_reinicios: vec![initial_stats],
        n_reinicios: 0,
    };

    for _ in 0..max_reinicios {
        stats.n_reinicios += 1;
        let (estado, hc_stats) = hill_climb_with_stats(problema);
        stats.seq_reinicios.push(hc_stats);

        if problema.solucao(&estado) {
            melhor_estado = estado;
            break;
        } else {
            let valor_estado = problema.avaliar(&estado);
            if valor_estado > valor_melhor_estado {
                melhor_estado = estado;
                valor_melhor_estado = valor_estado;
            }
        }
    }

    return (melhor_estado, stats);
}

#[cfg(test)]
mod hill_climb_restart_tests {
    use super::*;

    // Este teste não descreve bem a utilidade do hill climb com restart aleatório, apenas certifica que funciona.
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

        let estado_final = hill_climb_restart(&prob, 5000);
        assert!(prob.solucao(&estado_final));

        let (estado_final_stats, stats) = hill_climb_restart_with_stats(&prob, 5000);
        assert!(prob.solucao(&estado_final_stats));
        assert_eq!(stats.seq_reinicios.len(), (1 + stats.n_reinicios) as usize);
    }
}
