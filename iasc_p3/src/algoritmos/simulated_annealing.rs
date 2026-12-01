use rand::{random, seq::IndexedRandom};

use crate::ambiente::{Estado, Problema};

pub fn simulated_annealing<E: Estado>(
    problema: &impl Problema<E>,
    f_T: fn(u32) -> f64,
    t_max: u32,
) -> E {
    let mut estado = problema.estado_inicial();
    let mut valor_estado = problema.avaliar(estado);

    for t in 0..t_max {
        let temperatura = f_T(t);
        println!("f_T({t}) = {temperatura}");
        let sucessores = problema.sucessores(estado);
        let Some(sucessor) = sucessores.choose(&mut rand::rng()).copied() else {
            // early-return se não houver sucessores
            return estado;
        };

        if problema.solucao(sucessor) {
            estado = sucessor;
            break;
        }

        let valor_sucessor = problema.avaliar(sucessor);
        let delta_e = valor_sucessor - valor_estado;
        if delta_e > 0.0 || random::<f64>() < (delta_e / temperatura).exp() {
            if delta_e <= 0.0 {
                println!("worse state chosen")
            }
            estado = sucessor;
            valor_estado = valor_sucessor;
        }
    }

    return estado;
}

#[cfg(test)]
mod hill_climb_tests {
    use super::*;

    #[test]
    fn grelha_2d() {
        #[derive(Debug, PartialEq, Clone, Copy)]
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

            fn sucessores(&self, estado: Grelha2dEstado) -> Vec<Grelha2dEstado> {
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

            fn avaliar(&self, estado: Grelha2dEstado) -> f64 {
                let dist_x = self.meta.x.abs_diff(estado.x) as f64;
                let dist_y = self.meta.y.abs_diff(estado.y) as f64;
                let dist = (dist_x.powi(2) + dist_y.powi(2)).sqrt();

                self.meta_valor - dist
            }

            fn solucao(&self, estado: Grelha2dEstado) -> bool {
                self.meta == estado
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
        assert!(prob.solucao(estado_final))
    }
}
