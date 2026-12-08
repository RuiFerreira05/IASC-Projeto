/*!
Formulação e execução do Gerador Procedural de Dungeons (Dungeon Generator) como problema de procura local.

Formulação do Problema:

Numa grelha bidimensional de dimensões `largura` x `altura` (com margem de parede exterior de 1 célula),
posicionam-se `num_salas` salas retangulares:
- Estado: Vetor de salas (`Sala { x, y, w, h }`), onde `(x, y)` representa o canto superior esquerdo
  e `(w, h)` as dimensões da sala no interior da grelha.
- Vizinhança (Sucessores): Todos os estados válidos obtidos deslocando uma única sala em passos de
  1 ou 2 células nas quatro direções cardeais (cima, baixo, esquerda, direita) dentro dos limites do mapa.
- Função de Avaliação: `f(s) = -(custo_sobreposicao + custo_quadrantes + custo_corredores)`:
  - `custo_sobreposicao`: Penalização proporcional à área de interseção entre pares de salas
    (incluindo uma margem mínima de 1 célula de parede entre salas).
  - `custo_quadrantes`: Penalização por quadrantes do mapa sem qualquer centro de sala, promovendo
    a distribuição espacial pelo mapa.
  - `custo_corredores`: Penalização pelo comprimento excedente da Árvore Geradora Mínima (MST)
    que liga os centros das salas, evitando layouts excessivamente dispersos.
  O ótimo global corresponde a `f(s) = 0.0`.
*/

use crate::{
    algoritmos::{
        Algoritmos,
        hce_unico::{hce_unico, hce_unico_with_stats},
        hill_climb::{hill_climb, hill_climb_with_stats},
        hill_climb_estocastico::{hill_climb_estocastico, hill_climb_estocastico_with_stats},
        hill_climb_restart::{hill_climb_restart, hill_climb_restart_with_stats},
        simulated_annealing::{simulated_annealing, simulated_annealing_with_stats},
    },
    ambiente::{Estado, Problema},
};

/**
Executa o algoritmo selecionado sobre uma instância do Gerador de Dungeons e imprime os resultados.

Parâmetros:
- `algoritmo`: Estratégia de procura local (`Algoritmos`) e respetivos hiperparâmetros.
- `largura`: Largura total da grelha da dungeon (em células).
- `altura`: Altura total da grelha da dungeon (em células).
- `num_salas`: Número de salas retangulares a posicionar no mapa.
- `mostrar_mapa`: Se `true`, desenha a representação ASCII da dungeon final no terminal (com corredores MST).
- `stats`: Se `true`, executa a variante `*_with_stats` e imprime o resumo das métricas recolhidas.
*/
pub fn problema_dungeon(
    algoritmo: Algoritmos,
    largura: u32,
    altura: u32,
    num_salas: usize,
    mostrar_mapa: bool,
    stats: bool,
) {
    let problema = ProblemaDungeon::new(largura, altura, num_salas);

    let estado_solucao = match algoritmo {
        Algoritmos::HillClimb => {
            if stats {
                let (estado, st) = hill_climb_with_stats(&problema);
                println!("{st}");
                estado
            } else {
                hill_climb(&problema)
            }
        }
        Algoritmos::HillClimbEstocastico => {
            if stats {
                let (estado, st) = hill_climb_estocastico_with_stats(&problema);
                println!("{st}");
                estado
            } else {
                hill_climb_estocastico(&problema)
            }
        }
        Algoritmos::HCEUnico => {
            if stats {
                let (estado, st) = hce_unico_with_stats(&problema);
                println!("{st}");
                estado
            } else {
                hce_unico(&problema)
            }
        }
        Algoritmos::HillClimbRestart(r) => {
            if stats {
                let (estado, st) = hill_climb_restart_with_stats(&problema, r);
                println!("{st}");
                estado
            } else {
                hill_climb_restart(&problema, r)
            }
        }
        Algoritmos::SimulatedAnnealing(f, t) => {
            if stats {
                let (estado, st) = simulated_annealing_with_stats(&problema, f, t);
                println!("{st}");
                estado
            } else {
                simulated_annealing(&problema, f, t)
            }
        }
    };

    let avaliacao = problema.avaliar(&estado_solucao);
    let sobreposicoes = problema.contar_sobreposicoes(&estado_solucao);
    let (_, mst_len) = calcular_mst(&estado_solucao.salas);

    println!(
        "Avaliação final: {:.2} (válida: {})",
        avaliacao,
        problema.solucao(&estado_solucao)
    );
    println!(
        "Salas: {}, Sobreposições (c/ margem): {}, Comprimento corredores (MST): {}",
        estado_solucao.salas.len(),
        sobreposicoes,
        mst_len
    );

    if mostrar_mapa {
        display_dungeon(&problema, &estado_solucao);
    }
}

/// Representação de uma sala retangular na dungeon.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Sala {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Sala {
    fn centro(&self) -> (u32, u32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    /// Calcula a área de interseção considerando uma margem de 1 célula em redor de cada sala.
    fn area_sobreposicao_com_margem(&self, outra: &Sala) -> u32 {
        let ax1 = self.x.saturating_sub(1);
        let ay1 = self.y.saturating_sub(1);
        let ax2 = self.x + self.w + 1;
        let ay2 = self.y + self.h + 1;

        let bx1 = outra.x;
        let by1 = outra.y;
        let bx2 = outra.x + outra.w;
        let by2 = outra.y + outra.h;

        let inter_x = ax2.min(bx2).saturating_sub(ax1.max(bx1));
        let inter_y = ay2.min(by2).saturating_sub(ay1.max(by1));

        inter_x * inter_y
    }
}

/// Estado candidato do Gerador de Dungeons: conjunto de salas posicionadas no mapa.
#[derive(Debug, Clone)]
struct EstadoDungeon {
    salas: Vec<Sala>,
}
impl Estado for EstadoDungeon {}

struct ProblemaDungeon {
    largura: u32,
    altura: u32,
    num_salas: usize,
}

impl ProblemaDungeon {
    fn new(largura: u32, altura: u32, num_salas: usize) -> Self {
        assert!(
            largura >= 10 && altura >= 10,
            "Dimensões mínimas da dungeon são 10x10."
        );
        Self {
            largura,
            altura,
            num_salas,
        }
    }

    fn contar_sobreposicoes(&self, estado: &EstadoDungeon) -> usize {
        let mut count = 0;
        for i in 0..estado.salas.len() {
            for j in (i + 1)..estado.salas.len() {
                if estado.salas[i].area_sobreposicao_com_margem(&estado.salas[j]) > 0 {
                    count += 1;
                }
            }
        }
        count
    }

    fn quadrantes_vazios(&self, estado: &EstadoDungeon) -> usize {
        let mid_x = self.largura / 2;
        let mid_y = self.altura / 2;
        let mut ocupados = [false; 4];

        for sala in &estado.salas {
            let (cx, cy) = sala.centro();
            let q = match (cx >= mid_x, cy >= mid_y) {
                (false, false) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (true, true) => 3,
            };
            ocupados[q] = true;
        }

        let num_ocupados = ocupados.iter().filter(|&&o| o).count();
        let alvo_quadrantes = self.num_salas.min(4);
        alvo_quadrantes.saturating_sub(num_ocupados)
    }
}

impl Problema<EstadoDungeon> for ProblemaDungeon {
    fn estado_inicial(&self) -> EstadoDungeon {
        let max_w = (self.largura / 4).clamp(3, 8);
        let max_h = (self.altura / 4).clamp(3, 6);

        let salas = (0..self.num_salas)
            .map(|_| {
                let w = rand::random_range(3..=max_w);
                let h = rand::random_range(3..=max_h);
                let max_x = (self.largura - w - 1).max(1);
                let max_y = (self.altura - h - 1).max(1);
                let x = rand::random_range(1..=max_x);
                let y = rand::random_range(1..=max_y);
                Sala { x, y, w, h }
            })
            .collect();

        EstadoDungeon { salas }
    }

    fn sucessores(&self, estado: &EstadoDungeon) -> Vec<EstadoDungeon> {
        const DELTAS: [(i32, i32); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-2, 0),
            (2, 0),
            (0, -2),
            (0, 2),
        ];

        let mut sucessores = Vec::with_capacity(estado.salas.len() * DELTAS.len());

        for (idx, sala) in estado.salas.iter().enumerate() {
            for &(dx, dy) in &DELTAS {
                let nx = sala.x as i32 + dx;
                let ny = sala.y as i32 + dy;

                if nx < 1 || ny < 1 {
                    continue;
                }
                let nx = nx as u32;
                let ny = ny as u32;

                if nx + sala.w >= self.largura || ny + sala.h >= self.altura {
                    continue;
                }

                let mut novo_estado = estado.clone();
                novo_estado.salas[idx].x = nx;
                novo_estado.salas[idx].y = ny;
                sucessores.push(novo_estado);
            }
        }

        sucessores
    }

    fn avaliar(&self, estado: &EstadoDungeon) -> f64 {
        let mut area_sobreposicao = 0u32;
        for i in 0..estado.salas.len() {
            for j in (i + 1)..estado.salas.len() {
                area_sobreposicao += estado.salas[i].area_sobreposicao_com_margem(&estado.salas[j]);
            }
        }

        let custo_sobreposicao = area_sobreposicao as f64 * 50.0;
        let custo_quadrantes = self.quadrantes_vazios(estado) as f64 * 20.0;

        let (_, mst_len) = calcular_mst(&estado.salas);
        let ideal_mst = (estado.salas.len().saturating_sub(1) as f64)
            * ((self.largura + self.altura) as f64 * 0.25);
        let custo_corredores = (mst_len as f64 - ideal_mst).max(0.0);

        -(custo_sobreposicao + custo_quadrantes + custo_corredores)
    }

    fn solucao(&self, estado: &EstadoDungeon) -> bool {
        self.avaliar(estado) == 0.0
    }
}

/// Calcula a Árvore Geradora Mínima (algoritmo de Prim) sobre os centros das salas usando distância de Manhattan.
fn calcular_mst(salas: &[Sala]) -> (Vec<(usize, usize)>, u32) {
    let n = salas.len();
    if n <= 1 {
        return (Vec::new(), 0);
    }

    let centros: Vec<(u32, u32)> = salas.iter().map(Sala::centro).collect();
    let mut na_arvore = vec![false; n];
    let mut arestas = Vec::with_capacity(n - 1);
    let mut comprimento_total = 0u32;

    na_arvore[0] = true;

    for _ in 0..(n - 1) {
        let mut melhor_aresta = None;
        let mut melhor_dist = u32::MAX;

        for u in 0..n {
            if !na_arvore[u] {
                continue;
            }
            for v in 0..n {
                if na_arvore[v] {
                    continue;
                }
                let dist =
                    centros[u].0.abs_diff(centros[v].0) + centros[u].1.abs_diff(centros[v].1);
                if dist < melhor_dist {
                    melhor_dist = dist;
                    melhor_aresta = Some((u, v));
                }
            }
        }

        if let Some((u, v)) = melhor_aresta {
            na_arvore[v] = true;
            arestas.push((u, v));
            comprimento_total += melhor_dist;
        }
    }

    (arestas, comprimento_total)
}

fn display_dungeon(problema: &ProblemaDungeon, estado: &EstadoDungeon) {
    let mut grelha = vec![vec!['#'; problema.largura as usize]; problema.altura as usize];

    let (arestas, _) = calcular_mst(&estado.salas);

    // Escavar corredores em L entre os centros das salas ligadas pela MST
    for &(u, v) in &arestas {
        let (x1, y1) = estado.salas[u].centro();
        let (x2, y2) = estado.salas[v].centro();

        let (x_min, x_max) = (x1.min(x2), x1.max(x2));
        for x in x_min..=x_max {
            grelha[y1 as usize][x as usize] = ' ';
        }

        let (y_min, y_max) = (y1.min(y2), y1.max(y2));
        for y in y_min..=y_max {
            grelha[y as usize][x2 as usize] = ' ';
        }
    }

    // Escavar o interior das salas
    for sala in &estado.salas {
        for y in sala.y..(sala.y + sala.h) {
            for x in sala.x..(sala.x + sala.w) {
                grelha[y as usize][x as usize] = ' ';
            }
        }
    }

    for linha in &grelha {
        let s: String = linha.iter().collect();
        println!("{s}");
    }
}

#[cfg(test)]
mod dungeon_tests {
    use super::*;

    #[test]
    fn gera_dungeon_valida_com_simulated_annealing() {
        let prob = ProblemaDungeon::new(36, 18, 6);
        let f_t = |t: u32| 25.0 * 0.995_f64.powi(t.cast_signed());
        let estado = simulated_annealing(&prob, f_t, 3000);

        assert_eq!(estado.salas.len(), 6);
        assert_eq!(prob.contar_sobreposicoes(&estado), 0);
    }

    #[test]
    fn mst_liga_todas_as_salas() {
        let salas = vec![
            Sala {
                x: 1,
                y: 1,
                w: 3,
                h: 3,
            },
            Sala {
                x: 10,
                y: 1,
                w: 3,
                h: 3,
            },
            Sala {
                x: 10,
                y: 10,
                w: 3,
                h: 3,
            },
        ];
        let (arestas, len) = calcular_mst(&salas);
        assert_eq!(arestas.len(), 2);
        assert_eq!(len, 18);
    }
}
