use rand::{random, seq::IndexedRandom};

use crate::ambiente::{Estado, Problema};

pub fn simulated_annealing<E: Estado>(
    problema: &impl Problema<E>,
    #[allow(non_snake_case)] f_T: fn(u32) -> f64,
    t_max: u32,
) -> E {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = problema.avaliar(&estado);

    for t in 0..t_max {
        let temperatura = f_T(t);
        let sucessores = problema.sucessores(&estado);
        let Some(sucessor) = sucessores.choose(&mut rand::rng()) else {
            // early-return se não houver sucessores
            return estado;
        };

        if problema.solucao(sucessor) {
            estado = sucessor.clone();
            break;
        }

        let valor_sucessor = problema.avaliar(sucessor);
        let delta_e = valor_sucessor - valor_estado;
        if delta_e > 0.0 || random::<f64>() < (delta_e / temperatura).exp() {
            estado = sucessor.clone();
            valor_estado = valor_sucessor;
        }
    }

    return estado;
}

#[derive(Debug, Clone)]
pub struct SAStats<E: Estado> {
    pub seq_estados: Vec<E>,
    pub seq_temperaturas: Vec<f64>,
    pub n_aceites_melhor: u32,
    pub n_aceites_pior: u32,
    pub n_rejeicoes: u32,
}

pub fn simulated_annealing_with_stats<E: Estado>(
    problema: &impl Problema<E>,
    #[allow(non_snake_case)] f_T: fn(u32) -> f64,
    t_max: u32,
) -> (E, SAStats<E>) {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = problema.avaliar(&estado);

    let mut stats = SAStats {
        seq_estados: vec![estado.clone()],
        seq_temperaturas: vec![],
        n_aceites_melhor: 0,
        n_aceites_pior: 0,
        n_rejeicoes: 0,
    };

    for t in 0..t_max {
        let temperatura = f_T(t);
        stats.seq_temperaturas.push(temperatura);

        let sucessores = problema.sucessores(&estado);
        let Some(sucessor) = sucessores.choose(&mut rand::rng()) else {
            // early-return se não houver sucessores
            return (estado, stats);
        };

        if problema.solucao(sucessor) {
            estado = sucessor.clone();
            stats.seq_estados.push(estado.clone());
            stats.n_aceites_melhor += 1;
            break;
        }

        let valor_sucessor = problema.avaliar(sucessor);
        let delta_e = valor_sucessor - valor_estado;
        if delta_e > 0.0 {
            estado = sucessor.clone();
            valor_estado = valor_sucessor;
            stats.seq_estados.push(estado.clone());
            stats.n_aceites_melhor += 1;
        } else if random::<f64>() < (delta_e / temperatura).exp() {
            estado = sucessor.clone();
            valor_estado = valor_sucessor;
            stats.seq_estados.push(estado.clone());
            // prevenir n_aceites_pior bloated devido a planicie contar como negativo
            if delta_e != 0.0 {
                stats.n_aceites_pior += 1;
            }
        } else {
            stats.n_rejeicoes += 1;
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
            max_x: 100,
            max_y: 100,
        };

        let prob = Grelha2dProb {
            ambiente: grelha,
            meta: Grelha2dEstado { x: 5, y: 5 },
            meta_valor: 100.0,
        };

        // aumentei alguns valores neste teste dado que ajuda a verificar a quantidade de vezes
        // que um estado pior é selecionado e como a frequência deste acontecimento dá-se cada vez menos
        let f_T = |t: u32| 100.0 * 0.99_f64.powi(t.cast_signed());
        let estado_final = simulated_annealing(&prob, f_T, 2000);
        assert!(prob.solucao(&estado_final));

        let (estado_final_stats, stats) = simulated_annealing_with_stats(&prob, f_T, 2000);
        assert!(prob.solucao(&estado_final_stats));
        assert_eq!(
            stats.n_aceites_melhor + stats.n_aceites_pior + stats.n_rejeicoes,
            stats.seq_temperaturas.len() as u32
        );
        assert_eq!(
            stats.seq_estados.len(),
            (1 + stats.n_aceites_melhor + stats.n_aceites_pior) as usize
        );
    }
}
