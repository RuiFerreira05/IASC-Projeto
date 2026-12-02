use crate::ambiente::{Estado, Problema};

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

#[derive(Debug, Clone)]
pub struct HCStats<E: Estado> {
    pub seq_estados: Vec<E>,
}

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
