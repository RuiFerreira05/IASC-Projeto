# Projeto - Procura Local e Otimização (IASC)

Implementação de uma biblioteca modular de algoritmos de procura local (*Local Search*) e otimização heurística em espaço de estados em Rust, desenvolvida no âmbito da unidade curricular de Inteligência Artificial e Sistemas Cognitivos (Mestrado).

*Repositório Github:* https://github.com/RuiFerreira05/IASC-Projeto

## Módulos Expostos

A biblioteca expõe três módulos principais através de `src/lib.rs`:

- **`ambiente`**: Modela a abstração genérica de um problema de procura local independente do algoritmo de otimização. Define a trait marcadora `Estado` (exigindo `Debug + Clone`) e a trait `Problema<E: Estado>`, que formaliza o espaço de estados e a função objetivo através dos métodos `estado_inicial()`, `sucessores(&estado)`, `avaliar(&estado)` (convenção de maximização) e `solucao(&estado)`.
- **`algoritmos`**: Reúne cinco algoritmos canónicos de procura local, disponibilizando para cada um a função principal, uma estrutura de métricas (`*Stats<E>`) e uma variante instrumentada (`*_with_stats`) para análise experimental:
  - **`hill_climb`**: Implementa o *Hill Climbing* padrão (*Steepest-Ascent*), selecionando deterministicamente o sucessor que maximiza `avaliar` quando existe melhoria estrita. Inclui `HCStats` com a trajetória de estados percorrida (`seq_estados`).
  - **`hill_climb_estocastico`**: Implementa o *Hill Climbing* Estocástico, filtrando todos os sucessores com melhoria estrita e selecionando o próximo estado de forma aleatória uniforme. Inclui `HCEStats` com `seq_estados` e o número de sucessores válidos por iteração (`n_sucessores_validos`).
  - **`hce_unico`**: Implementa o *Hill Climbing* Estocástico Único (*First-Choice Hill Climbing*), baralhando a vizinhança e transitando imediatamente para o primeiro sucessor melhorante encontrado. Inclui `HCEUnicoStats` com `seq_estados` e o total de avaliações efetuadas (`n_avaliacoes`).
  - **`hill_climb_restart`**: Implementa o *Hill Climbing* com Reinício Aleatório (*Random-Restart Hill Climbing*), executando uma subida inicial seguida de até `max_reinicios` execuções independentes de `hill_climb` com paragem antecipada ao atingir `solucao`. Inclui `HCRStats` com `seq_reinicios` (`Vec<HCStats<E>>`) e `n_reinicios`.
  - **`simulated_annealing`**: Implementa o Recozimento Simulado (*Simulated Annealing*), aceitando movimentos de melhoria (ΔE > 0) e permitindo aceitar movimentos de degradação com probabilidade de Metropolis P(ΔE, T) = exp(ΔE / T), regida por uma função de temperatura f_T(t) até `t_max` iterações. Inclui `SAStats` com `seq_estados`, `seq_temperaturas`, `n_aceites_melhor`, `n_aceites_pior` e `n_rejeicoes`.
- **`test_apps`**: Disponibiliza aplicações de demonstração e validação sobre problemas de otimização:
  - **`problema_dungeon`**: Modela um Gerador Procedural de Dungeons (*Dungeon Generator*) numa grelha `largura` × `altura`, posicionando `num_salas` salas retangulares de forma a minimizar sobreposições, quadrantes vazios e comprimento excedente da Árvore Geradora Mínima (MST). Expõe a função `problema_dungeon(...)` com renderização ASCII da masmorra e exibição das estatísticas de execução.
  - **`problema_rainha`**: Modela o Problema das N-Rainhas (*N-Queens Problem*) numa grelha `max_x` × `max_y` (uma rainha por coluna, avaliando o simétrico do total de colisões horizontais, diagonais e antidiagonais). Expõe a função `problema_rainha(...)` com visualização ASCII do tabuleiro e exibição das estatísticas de execução.

## Exemplo de Utilização

A separação entre a formulação do problema (`Problema<E>`) e os algoritmos permite aplicar qualquer estratégia de procura local sobre o mesmo domínio:

```rust
use iasc_p3::{
    algoritmos::{
        hill_climb_restart::hill_climb_restart,
        simulated_annealing::simulated_annealing_with_stats,
    },
    ambiente::{Estado, Problema},
};

// Assumindo um tipo `MeuEstado: Estado` e uma instância `problema: impl Problema<MeuEstado>`:

// 1. Hill Climbing com até 100 reinícios aleatórios
let solucao_hcr = hill_climb_restart(&problema, 100);

// 2. Simulated Annealing com decaimento exponencial da temperatura e recolha de estatísticas
let f_t = |t: u32| 10.0 * 0.99_f64.powi(t.cast_signed());
let (solucao_sa, stats) = simulated_annealing_with_stats(&problema, f_t, 2000);
println!(
    "Aceites (+): {}, Aceites (-): {}, Rejeições: {}",
    stats.n_aceites_melhor, stats.n_aceites_pior, stats.n_rejeicoes
);
```

## Como correr a aplicação exemplo

A biblioteca possui uma aplicação exemplo em `src/main.rs` que executa o Gerador Procedural de Dungeons (`problema_dungeon`). A execução desta aplicação pode ser feita de duas formas:

### Com o toolchain Rust instalado (ou `cargo`)

Para correr a aplicação a partir da pasta `iasc_p3`:

```bash
cargo run
```

A flag `--release` pode ser adicionada para uma execução mais rápida em instâncias de maior dimensão.

### Sem o toolchain Rust instalado

Em caso de não ter o toolchain Rust disponível, encontram-se também disponíveis os binários pré-compilados da aplicação na diretoria `target/release/`:

- Para Linux: `./target/release/iasc_p3`
- Para Windows: `.\target\release\iasc_p3.exe`

### Como configurar a aplicação exemplo

Os parâmetros da execução de exemplo são configurados diretamente na chamada a `problema_dungeon(...)` nas linhas 4-11 do ficheiro `src/main.rs`:
- `algoritmo`: Variante do enum `Algoritmos` (`HillClimb`, `HillClimbEstocastico`, `HCEUnico`, `HillClimbRestart(max_reinicios)` ou `SimulatedAnnealing(f_T, t_max)`).
- `largura` e `altura`: Dimensões totais da grelha da Dungeon (em células).
- `num_salas`: Número de salas retangulares a posicionar no mapa.
- `mostrar_mapa`: Booleano que controla a impressão da representação ASCII da dungeon final (com corredores MST).
- `stats`: Booleano que ativa a recolha e apresentação das métricas da variante `*_with_stats`.

## Como correr os testes

A biblioteca inclui testes unitários em cada módulo de algoritmo (`grelha_2d`), validando tanto as funções base como as respetivas variantes `*_with_stats` e invariantes das estruturas `*Stats`.

Para executar os testes a partir da pasta `iasc_p3`:

```bash
cargo test
```

Ou a partir da raiz do repositório:

```bash
cargo test --manifest-path iasc_p3/Cargo.toml
```

## Como aceder à documentação

A documentação da biblioteca (com fundamentação teórica detalhada, formulações matemáticas e descrição de cada módulo e estrutura de estatísticas) pode ser gerada em formato HTML via `rustdoc`:

```bash
cargo doc
```

Para compilar e abrir automaticamente a documentação no browser padrão:

```bash
cargo doc --open
```

## Uso de IA

IA foi utilizada para apoio na elaboração da documentação técnica (comentários `rustdoc` e `README.md`).

A implementação da biblioteca, a estruturação dos algoritmos de procura local e a modelação do problema de teste foram desenvolvidas pelo estudante.
