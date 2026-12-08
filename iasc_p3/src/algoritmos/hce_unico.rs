/*!
Implementação do algoritmo Hill Climbing Estocástico Único (First-Choice Hill Climbing).

Fundamentação Teórica:

Em problemas com fatores de ramificação elevados (muitos vizinhos por estado), avaliar toda a
vizinhança N(s) em cada iteração pode ser computacionalmente proibitivo. O First-Choice
Hill Climbing (aqui designado HCE Único) otimiza este processo:

1. Gera os sucessores N(s) e baralha-os aleatoriamente (shuffle) para garantir ausência de viés na ordem de geração.
2. Avalia sequencialmente os sucessores baralhados e transita imediatamente para o primeiro
   sucessor s' que satisfaça f(s') > f(s), sem avaliar os restantes vizinhos.
3. Caso nenhum sucessor na vizinhança melhore o estado atual, termina no ótimo local atingido.

Propriedades:
- Eficiência por iteração: Reduz significativamente o número de chamadas à função avaliar
  quando existem muitos vizinhos melhorantes, mantendo a natureza estocástica da escolha.
*/

use std::fmt;

use rand::seq::SliceRandom;

use crate::ambiente::{Estado, Problema};

/**
Executa o algoritmo Hill Climbing Estocástico Único (First-Choice) sobre o problema fornecido.

Baralha os sucessores do estado corrente e avança imediatamente para o primeiro sucessor encontrado
com avaliação estritamente superior à atual. Termina quando nenhum sucessor apresenta melhoria.
*/
pub fn hce_unico<E: Estado>(problema: &impl Problema<E>) -> E {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        let mut sucessores = problema.sucessores(&estado);

        // shuffle para garantir escolha aleatoria
        sucessores.shuffle(&mut rand::rng());

        let novo_estado = sucessores
            .into_iter()
            .find(|e| problema.avaliar(e) > valor_estado);

        match novo_estado {
            Some(e) => {
                valor_estado = problema.avaliar(&e);
                estado = e;
            }
            _ => break,
        };
    }

    return estado;
}

/**
Estrutura de estatísticas recolhidas durante a execução de hce_unico_with_stats.
*/
#[derive(Debug, Clone)]
pub struct HCEUnicoStats<E: Estado> {
    /// Sequência ordenada de estados visitados durante a procura.
    pub seq_estados: Vec<E>,
    /// Número total de chamadas efetuadas à função de avaliação avaliar na pesquisa de sucessores melhorantes.
    pub n_avaliacoes: u32,
}

impl<E: Estado> fmt::Display for HCEUnicoStats<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Stats [HCE Único] -> iterações: {}, avaliações: {}",
            self.seq_estados.len(),
            self.n_avaliacoes
        )
    }
}

/**
Executa o algoritmo Hill Climbing Estocástico Único registando estatísticas de execução.

Apresenta comportamento idêntico a hce_unico, retornando o tuplo (estado_final, stats),
onde stats contabiliza a sequência de estados visitados e o total de avaliações realizadas em HCEUnicoStats.
*/
pub fn hce_unico_with_stats<E: Estado>(problema: &impl Problema<E>) -> (E, HCEUnicoStats<E>) {
    let mut stats = HCEUnicoStats {
        seq_estados: vec![],
        n_avaliacoes: 0,
    };

    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        stats.seq_estados.push(estado.clone());
        let mut sucessores = problema.sucessores(&estado);

        // shuffle para garantir escolha aleatoria
        sucessores.shuffle(&mut rand::rng());

        let novo_estado = sucessores.into_iter().find(|e| {
            stats.n_avaliacoes += 1;
            problema.avaliar(e) > valor_estado
        });

        match novo_estado {
            Some(e) => {
                valor_estado = problema.avaliar(&e);
                estado = e;
            }
            _ => break,
        };
    }

    return (estado, stats);
}

#[cfg(test)]
mod hce_unico_tests {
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

        let estado_final = hce_unico(&prob);
        assert!(prob.solucao(&estado_final));

        let (estado_final_stats, stats) = hce_unico_with_stats(&prob);
        assert!(prob.solucao(&estado_final_stats));
        assert!(!stats.seq_estados.is_empty());
        assert!(stats.n_avaliacoes >= 1);
    }
}
