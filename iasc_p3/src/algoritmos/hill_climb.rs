/*!
Implementação do algoritmo de procura local Hill Climbing padrão (Steepest-Ascent Hill Climbing).

Fundamentação Teórica:

O Hill Climbing (subida de colina) é um algoritmo de otimização local guloso (greedy) que procura
maximizar a função objetivo f(s) movendo-se iterativamente na direção de maior crescimento imediato:

1. Inicializa o estado corrente: s <- estado_inicial().
2. Em cada iteração, gera toda a vizinhança N(s) e identifica o sucessor ótimo local:
   s' = argmax_{x in N(s)} f(x)
3. Se f(s') > f(s) (melhoria estrita), transita para s <- s'.
4. Caso contrário, nenhum vizinho melhora o estado atual, pelo que o algoritmo termina num ótimo local
   (ou global) e retorna s.

Propriedades:
- Memória: O(1) além da geração da vizinhança instantânea (não mantém histórico de caminhos).
- Completude: Não garantida; pode estagnar em máximos locais, planícies (plateaus) ou cristas (ridges).
*/

use std::fmt;

use crate::ambiente::{Estado, Problema};

/**
Executa o algoritmo Hill Climbing padrão (Steepest-Ascent) sobre o problema fornecido.

Em cada passo, avalia todos os sucessores do estado corrente e avança para aquele que apresenta
o maior valor segundo avaliar, desde que supere estritamente o valor do estado atual.
Termina quando não existir nenhum sucessor com melhoria estrita, retornando o máximo local atingido.
*/
pub fn hill_climb<E: Estado>(problema: &impl Problema<E>) -> E {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        let sucessores = problema.sucessores(&estado);
        let novo_estado = sucessores
            .into_iter()
            .max_by(|a, b| problema.avaliar(a).total_cmp(&problema.avaliar(b)));

        match novo_estado {
            Some(e) if problema.avaliar(&e) > valor_estado => {
                valor_estado = problema.avaliar(&e);
                estado = e;
            }
            _ => break,
        }
    }

    return estado;
}

/**
Estrutura de estatísticas recolhidas durante a execução de hill_climb_with_stats.
*/
#[derive(Debug, Clone)]
pub struct HCStats<E: Estado> {
    /// Sequência ordenada de estados visitados desde o estado inicial até ao ótimo local final.
    /// O número de iterações realizadas corresponde a seq_estados.len().
    pub seq_estados: Vec<E>,
}

impl<E: Estado> fmt::Display for HCStats<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Stats [Hill Climb] -> iterações: {}",
            self.seq_estados.len()
        )
    }
}

/**
Executa o algoritmo Hill Climbing padrão registando a trajetória de estados percorrida.

Apresenta comportamento idêntico a hill_climb, retornando o tuplo (estado_final, stats),
onde stats contém a sequência completa de estados visitados em HCStats.
*/
pub fn hill_climb_with_stats<E: Estado>(problema: &impl Problema<E>) -> (E, HCStats<E>) {
    let mut stats = HCStats {
        seq_estados: Vec::new(),
    };

    let mut estado = problema.estado_inicial();
    let mut valor_estado = f64::NEG_INFINITY;

    loop {
        stats.seq_estados.push(estado.clone());
        let sucessores = problema.sucessores(&estado);
        let novo_estado = sucessores
            .into_iter()
            .max_by(|a, b| problema.avaliar(a).total_cmp(&problema.avaliar(b)));

        match novo_estado {
            Some(e) if problema.avaliar(&e) > valor_estado => {
                valor_estado = problema.avaliar(&e);
                estado = e;
            }
            _ => break,
        }
    }

    return (estado, stats);
}

#[cfg(test)]
mod hill_climb_tests {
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

        let estado_final = hill_climb(&prob);
        assert!(prob.solucao(&estado_final));

        let (estado_final_stats, stats) = hill_climb_with_stats(&prob);
        assert!(prob.solucao(&estado_final_stats));
        assert!(!stats.seq_estados.is_empty());
    }
}
