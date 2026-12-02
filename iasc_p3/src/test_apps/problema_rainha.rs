use std::collections::HashMap;

use crate::{
    algoritmos::{
        hce_unico::{HCEUnicoStats, hce_unico, hce_unico_with_stats},
        hill_climb::{HCStats, hill_climb, hill_climb_with_stats},
        hill_climb_estocastico::{
            HCEStats, hill_climb_estocastico, hill_climb_estocastico_with_stats,
        },
        hill_climb_restart::{HCRStats, hill_climb_restart, hill_climb_restart_with_stats},
        simulated_annealing::{SAStats, simulated_annealing, simulated_annealing_with_stats},
    },
    ambiente::{Estado, Problema},
};

pub enum Algoritmos {
    HillClimb,
    HillClimbEstocastico,
    HCEUnico,
    HillClimbRestart(u32),
    SimulatedAnnealing(fn(u32) -> f64, u32),
}

pub fn problema_rainha(
    algoritmo: Algoritmos,
    max_x: u32,
    max_y: u32,
    mostrar_tabuleiro: bool,
    stats: bool,
) {
    let problema = ProblemaRainha { max_x, max_y };

    let estado_solucao = match algoritmo {
        Algoritmos::HillClimb => {
            if stats {
                let (estado, st) = hill_climb_with_stats(&problema);
                display_hc_stats(&st);
                estado
            } else {
                hill_climb(&problema)
            }
        }
        Algoritmos::HillClimbEstocastico => {
            if stats {
                let (estado, st) = hill_climb_estocastico_with_stats(&problema);
                display_hce_stats(&st);
                estado
            } else {
                hill_climb_estocastico(&problema)
            }
        }
        Algoritmos::HCEUnico => {
            if stats {
                let (estado, st) = hce_unico_with_stats(&problema);
                display_hce_unico_stats(&st);
                estado
            } else {
                hce_unico(&problema)
            }
        }
        Algoritmos::HillClimbRestart(r) => {
            if stats {
                let (estado, st) = hill_climb_restart_with_stats(&problema, r);
                display_hcr_stats(&st);
                estado
            } else {
                hill_climb_restart(&problema, r)
            }
        }
        Algoritmos::SimulatedAnnealing(f, t) => {
            if stats {
                let (estado, st) = simulated_annealing_with_stats(&problema, f, t);
                display_sa_stats(&st);
                estado
            } else {
                simulated_annealing(&problema, f, t)
            }
        }
    };

    println!("Solução encontrada: {:?}", estado_solucao.e);
    println!("Colisões: {}", -(problema.avaliar(&estado_solucao)));
    if mostrar_tabuleiro {
        display_board(problema, &estado_solucao.e)
    };
}

fn display_hc_stats<E: Estado>(stats: &HCStats<E>) {
    println!(
        "Stats [Hill Climb] -> iterações: {}",
        stats.seq_estados.len()
    );
}

fn display_hce_stats<E: Estado>(stats: &HCEStats<E>) {
    let media_validos = if stats.n_sucessores_validos.is_empty() {
        0.0
    } else {
        stats.n_sucessores_validos.iter().sum::<usize>() as f64
            / stats.n_sucessores_validos.len() as f64
    };
    println!(
        "Stats [Hill Climb Estocástico] -> iterações: {}, média sucessores válidos: {:.2}",
        stats.seq_estados.len(),
        media_validos
    );
}

fn display_hce_unico_stats<E: Estado>(stats: &HCEUnicoStats<E>) {
    println!(
        "Stats [HCE Único] -> iterações: {}, avaliações: {}",
        stats.seq_estados.len(),
        stats.n_avaliacoes
    );
}

fn display_hcr_stats<E: Estado>(stats: &HCRStats<E>) {
    let total_iter: usize = stats
        .seq_reinicios
        .iter()
        .map(|s| s.seq_estados.len())
        .sum();
    let media_iter = if stats.seq_reinicios.is_empty() {
        0.0
    } else {
        total_iter as f64 / stats.seq_reinicios.len() as f64
    };
    println!(
        "Stats [Hill Climb Restart] -> reinícios: {}, execuções: {}, iterações totais: {} (média/exec: {:.2})",
        stats.n_reinicios,
        stats.seq_reinicios.len(),
        total_iter,
        media_iter
    );
}

fn display_sa_stats<E: Estado>(stats: &SAStats<E>) {
    let temp_ini = stats.seq_temperaturas.first().copied().unwrap_or(0.0);
    let temp_fim = stats.seq_temperaturas.last().copied().unwrap_or(0.0);
    println!(
        "Stats [Simulated Annealing] -> iterações: {}, aceites (+): {}, aceites (-): {}, rejeições: {}, T: {:.4} -> {:.4}",
        stats.seq_temperaturas.len(),
        stats.n_aceites_melhor,
        stats.n_aceites_pior,
        stats.n_rejeicoes,
        temp_ini,
        temp_fim
    );
}

fn display_board(problema: ProblemaRainha, solucao: &[u32]) {
    let colunas = problema.max_x;
    let linhas = problema.max_y;

    for l in 0..linhas {
        for _ in 0..colunas {
            print!("+---")
        }
        println!("+");
        for c in 0..colunas {
            print!("| {} ", if solucao[c as usize] == l { "*" } else { " " })
        }
        println!("|");
    }

    for _ in 0..colunas {
        print!("+---")
    }
    println!("+")
}

struct ProblemaRainha {
    max_x: u32,
    max_y: u32,
}

#[derive(Debug, Clone)]
struct EstadoRainha {
    e: Vec<u32>,
}
impl Estado for EstadoRainha {}

impl Problema<EstadoRainha> for ProblemaRainha {
    fn estado_inicial(&self) -> EstadoRainha {
        let e: Vec<u32> = (0..self.max_x)
            .map(|_| rand::random_range(0..self.max_y))
            .collect();

        EstadoRainha { e }
    }

    fn sucessores(&self, estado: &EstadoRainha) -> Vec<EstadoRainha> {
        let mut sucessores: Vec<EstadoRainha> = Vec::with_capacity(
            (self.max_x * self.max_y.saturating_sub(1)) // controi um vetor de tamanho x*(y-1) (eliminando o estado atual de aparecer nos sucessores)
                .try_into()
                .unwrap(),
        );

        for x in 0..self.max_x {
            for y in 0..self.max_y {
                if y == estado.e[x as usize] {
                    continue;
                }
                let mut estado_novo = estado.clone();
                estado_novo.e[x as usize] = y;
                sucessores.push(estado_novo);
            }
        }

        sucessores
    }

    fn avaliar(&self, estado: &EstadoRainha) -> f64 {
        let mut hor_count = HashMap::new();
        let mut diag_count = HashMap::new();
        let mut anti_diag_count = HashMap::new();

        for (x, &y) in estado.e.iter().enumerate() {
            let x = x as i32;
            let y = y as i32;
            *hor_count.entry(y).or_insert(0u32) += 1;
            *diag_count.entry(x - y).or_insert(0u32) += 1;
            *anti_diag_count.entry(x + y).or_insert(0u32) += 1;
        }

        let colisoes: u32 = hor_count.values().map(|&v| v * (v - 1) / 2).sum::<u32>()
            + diag_count.values().map(|&v| v * (v - 1) / 2).sum::<u32>()
            + anti_diag_count
                .values()
                .map(|&v| v * (v - 1) / 2)
                .sum::<u32>();

        -(colisoes as f64)
    }

    fn solucao(&self, estado: &EstadoRainha) -> bool {
        self.avaliar(estado) == 0.0
    }
}
