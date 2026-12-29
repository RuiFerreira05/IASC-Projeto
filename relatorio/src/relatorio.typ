#set document(
  title: "Relatório de Projeto — Inteligência Artificial e Sistemas Cognitivos",
  author: "Rui Ferreira (A51597)",
)

#set page(
  paper: "a4",
  margin: (top: 2.5cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(100))
      #grid(
        columns: (1fr, 1fr),
        align(left)[ISEL — Inteligência Artificial e Sistemas Cognitivos], align(right)[Rui Ferreira (A51597)],
      )
      #line(length: 100%, stroke: 0.4pt + luma(200))
    ]
  },
  footer: context {
    if counter(page).get().first() > 1 [
      #line(length: 100%, stroke: 0.4pt + luma(200))
      #set text(size: 8.5pt, fill: luma(100))
      #grid(
        columns: (1fr, 1fr),
        align(left)[Ano Letivo 2026/2027 — 1º Semestre],
        align(right)[Página #counter(page).display() de #counter(page).final().first()],
      )
    ]
  },
)

#set text(
  font: "Libertinus Serif",
  size: 10.5pt,
  lang: "pt",
  region: "PT",
)

#set par(
  justify: true,
  leading: 0.65em,
)

#set heading(numbering: "1.1.")

#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  v(0.4cm)
  text(size: 15pt, weight: "bold", fill: rgb("#1a365d"), it)
  v(0.2cm)
  line(length: 100%, stroke: 1pt + rgb("#1a365d"))
  v(0.3cm)
}

#show heading.where(level: 2): it => {
  v(0.3cm)
  text(size: 12pt, weight: "bold", fill: rgb("#2b4c7e"), it)
  v(0.15cm)
}

#show heading.where(level: 3): it => {
  v(0.2cm)
  text(size: 10.5pt, weight: "bold", fill: luma(50), it)
  v(0.1cm)
}

#show raw.where(block: false): box.with(
  fill: luma(240),
  inset: (x: 3pt, y: 0pt),
  outset: (y: 2pt),
  radius: 2pt,
)

#show raw.where(block: true): block.with(
  fill: luma(245),
  stroke: (left: 2.5pt + rgb("#2b4c7e")),
  inset: 8pt,
  radius: 3pt,
  width: 100%,
)

#let callout(title, body, color: rgb("#2b4c7e")) = block(
  fill: color.lighten(93%),
  stroke: (left: 3pt + color),
  inset: 10pt,
  radius: 3pt,
  width: 100%,
  [
    #text(weight: "bold", fill: color)[#title] \
    #body
  ],
)

// ==================== CAPA ====================
#align(center)[
  #v(1.2cm)
  #text(size: 13pt, weight: "bold", fill: rgb("#1a365d"))[
    INSTITUTO SUPERIOR DE ENGENHARIA DE LISBOA
  ] \
  #v(0.2cm)
  #text(size: 11pt, fill: luma(70))[
    Departamento de Engenharia Informática \
    Mestrado em Engenharia Informática e de Computadores
  ]
  #v(2.8cm)
  #line(length: 80%, stroke: 1.5pt + rgb("#1a365d"))
  #v(0.6cm)
  #text(size: 20pt, weight: "bold", fill: rgb("#1a365d"))[
    Inteligência Artificial e Sistemas Cognitivos
  ]
  #v(0.4cm)
  #text(size: 14pt, weight: "medium", fill: luma(50))[
    Relatório Técnico e de Rastreabilidade do Projeto \
    (Partes 1, 2 e 3)
  ]
  #v(0.6cm)
  #line(length: 80%, stroke: 1.5pt + rgb("#1a365d"))
  #v(2.5cm)
  #grid(
    columns: (auto, auto),
    gutter: 12pt,
    align: (right, left),
    [*Autor:*], [Rui Ferreira (A51597)],
    [*Docente:*], [Luís Morgado],
    [*Unidade Curricular:*], [Inteligência Artificial e Sistemas Cognitivos (IASC)],
    [*Ano Letivo:*], [2026/2027 — 1º Semestre],
    [*Repositório:*], [`IASC-Projeto`],
  )
  #v(1fr)
  #text(size: 9.5pt, fill: luma(100))[
    Lisboa, Dezembro de 2026
  ]
]

#pagebreak()

// ==================== ÍNDICE ====================
#outline(
  title: [Índice],
  indent: auto,
  depth: 3,
)

// ==================== 1. INTRODUÇÃO ====================
= Introdução

Este relatório documenta o desenvolvimento e a análise do projeto da unidade curricular de *Inteligência Artificial e Sistemas Cognitivos (IASC)*, realizado em 2026/2027 no Instituto Superior de Engenharia de Lisboa (ISEL). O trabalho divide-se em três bibliotecas autónomas e respetivas aplicações de demonstração em *Rust*:

1. *Parte 1 (`iasc_p1`):* Biblioteca de Redes Neuronais Artificiais Multicamada (_Multi-Layer Perceptron_, MLP) com retropropagação e termo de momento, aplicada ao reconhecimento de dígitos manuscritos do conjunto de dados MNIST.
2. *Parte 2 (`iasc_p2`):* Biblioteca de Aprendizagem por Reforço (_Reinforcement Learning_) baseada em métodos de Diferença Temporal (_Temporal Difference_, TD), com suporte a políticas de seleção de ação (`Politica`) e algoritmos _on-policy_ (`Sarsa`) e _off-policy_ (`QLearning`), testada num Mundo de Grelha $15 times 15$ com obstáculos.
3. *Parte 3 (`iasc_p3`):* Biblioteca de Raciocínio Automático para Otimização e Procura Local (_Local Search_), com cinco variantes algorítmicas (quatro de _Hill Climbing_ e _Simulated Annealing_) e recolha de estatísticas, aplicada ao Problema das N-Rainhas e a um Gerador Procedural de Masmorras (_Dungeon Generator_).

Cada parte foi desenvolvida de forma incremental ao longo de três entregas (`e1`, `e2` e `e3`), com testes unitários e de integração, documentação `rustdoc` ligada aos conceitos das aulas e um executável em `main.rs`.

== Principais Dificuldades e Resoluções ao Longo do Desenvolvimento

A evolução das três bibliotecas ao longo do semestre obrigou a várias alterações de arquitetura e à resolução de problemas práticos:

- Na *Parte 1*, `Neuronio` começou na Entrega 1 (`p1e1`) sem estado interno, calculando a ativação de forma puramente funcional. Para suportar retropropagação, foi preciso passar a guardar a soma de ativação $h$, a saída $y$ e a derivada $y'$, além de transformar `Camada` num `enum` (`Entrada` e `Densa`) para reter o vetor $y^((n-1))$ usado no ajuste dos pesos.
- Ainda na *Parte 1*, depois de validar portas lógicas (`logic_gate_tests.rs`) e barras verticais simples (`vbar_tests.rs`), tentou-se contar barras verticais numa grelha $100 times 100$ (10 000 entradas), mas a rede densa inicial revelou-se inviável para essa dimensão. Essa experiência acabou por ser abandonada, avançando-se para o MNIST na Entrega 3 (`p1e3`).
- No arranque da *Parte 2*, o repositório teve de ser reorganizado: inicialmente tinha apenas um pacote chamado `projeto`, que foi dividido nas subpastas `iasc_p1/` e `iasc_p2/`. Isso partiu temporariamente os caminhos de importação nos testes e o `Cargo.lock`, obrigando a atualizar as referências para `iasc_p1`.
- Também na *Parte 2*, as abstrações chegaram tarde: em `p2e1`, `Politica` e `Aprendizagem` eram tipos concretos presos a `Greedy` e `Sarsa`. Ao passar para _traits_ em `p2e2` (`Agente<P: Politica, A: Aprendizagem>`) para integrar `QLearning`, a aplicação inicial de 489 linhas deixou de compilar e teve de ser removida e refeita em `p2e3`.
- Na *Parte 3* (`p3e1`–`p3e3`), o compilador Rust e os testes evidenciaram diferenças entre o pseudocódigo dos slides e a inicialização segura em Rust (como o comentário em `hill_climb_restart.rs` sobre estados não inicializados), além de um bug na contagem de planícies ($Delta E = 0$) em `simulated_annealing_with_stats` que faz falhar o teste `grelha_2d`.

// ==================== 2. PARTE 1 ====================
= Projeto - Parte 1: Redes Neuronais Artificiais

== Evolução ao Longo das Entregas

A Parte 1 foi desenvolvida entre 14 de setembro e 11 de outubro de 2026, evoluindo ao longo de três entregas formais (`p1e1`/`entrega_1`, `p1e2`/`entrega_2` e `p1e3`/`entrega_3`), conforme sintetizado na @tab-p1-timeline.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Entrega*], [*Período*], [*Marcos de Desenvolvimento*],
    [`p1e1` (`entrega_1`)],
    [14–26 Set],
    [Implementação de `Phi`, `Neuronio`, `Camada` e `RedeNeuronal` (propagação direta); refatorização com estado (`h`, `y`, `y_derivada`) e `Camada` como `enum`; inicialização manual; testes de 7 portas lógicas (`logic_gate_tests.rs`).],

    [`p1e2` (`entrega_2`)],
    [22 Set–04 Out],
    [Derivadas em `Phi` e retropropagação; testes de treino AND/OR/XOR (`train_tests.rs`); testes de barras verticais (`vbar_tests.rs`); termo de momento $beta$ (`momentum_tests.rs`).],

    [`p1e3` (`entrega_3`)],
    [09–11 Out],
    [Integração da _crate_ `mnist` e ficheiros binários IDX em `data/`; aplicação `main.rs` com telemetria por época, matriz de confusão e `OUTPUT_EXEMPLO.md`.],
  ),
  caption: [Cronologia da evolução da Parte 1 (`iasc_p1`) ao longo das três entregas.],
) <tab-p1-timeline>

Na *Entrega 1*, o foco centrou-se na modelação estrutural da rede e na propagação direta (_feedforward_). A principal mudança arquitetural desta fase consistiu em dotar os neurónios de estado interno: inicialmente, `Neuronio` não guardava estado, mas a preparação para a aprendizagem exigiu registar `h`, `y` e `y_derivada`. Logo de seguida, `Camada` foi convertida num `enum` com duas variantes (`Entrada` e `Densa`), simplificando a cadeia de propagação em `RedeNeuronal::propagar`. A validação funcional desta fase foi garantida em `tests/logic_gate_tests.rs` com pesos manuais para as portas `AND`, `OR`, `NOT`, `NAND`, `NOR`, `XOR` e `XNOR`.

Na *Entrega 2*, implementou-se o algoritmo de retropropagação e o termo de momento. Os testes em `tests/train_tests.rs` e `tests/momentum_tests.rs` validaram analiticamente os gradientes de um passo, a equivalência de $beta = 0$ com o gradiente padrão e a capacidade de convergencia em problemas não linearmente separáveis como o XOR. Paralelamente, foi testada a deteção de barras verticais em grelhas binárias (`tests/vbar_tests.rs`), tendo sido abandonada uma experiência de contagem em grelhas $100 times 100$.

Na *Entrega 3*, a biblioteca foi aplicada a um problema real de classificação de dígitos manuscritos (MNIST), dotando `main.rs` de carregamento de dados em formato IDX, normalização de píxeis, codificação _one-hot_ dos rótulos, paragem antecipada e geração de matriz de confusão.

== Relação com o Suporte Teórico

A implementação de `iasc_p1` segue a formalização dos slides de *Redes Neuronais Artificiais* (Partes 1 a 4). Em `neuronio.rs`, cada unidade calcula a soma de ativação $h = w dot x + b = sum_(i=1)^d w_i x_i + b$ e aplica $y = phi(h)$ (Partes 1 e 2), onde os pesos $w$ definem a orientação da fronteira de discriminação e o pendor $b$ o seu deslocamento.

As quatro funções de ativação estudadas estão agrupadas no enumerado `Phi` (`phi.rs`): `Degrau` (classificação binária abrupta, derivada nula), `Relu` ($max(0, h)$), `Sigmoide` ($phi(h) = (1 + e^(-h))^(-1) in [0, 1]$) e `Tanh` ($tanh(h) in [-1, 1]$, útil para codificação bipolar $+1 / -1$ como no XOR).

Tal como visto na Parte 2 dos slides, uma única camada não resolve o problema XOR. Em `rede.rs`, o encadeamento de camadas densas (`Camada::Densa`) projeta as entradas para espaços onde os padrões se tornam linearmente separáveis, na linha do Teorema da Aproximação Universal. Para o treino (`rede.rs` e `neuronio.rs`), a aprendizagem minimiza a perda quadrática $L(y, y^N) = 1/2 sum_(k=1)^K (y_k^N - y_k)^2$ (Parte 3), com erro na saída $delta_k^N = y_k^N - y_k$ (`delta_saida`). Percorrendo as camadas no sentido inverso em `retropropagar`, aplica-se a regra da cadeia:
$ delta_i^((n-1)) = sum_(j=1)^(d^((n))) w_(j,i)^((n)) dot delta_j^((n)) dot phi'(h_j^((n))) $
Por fim, em `Neuronio::adaptar`, junta-se o termo de momento $beta$ (Parte 4, para atenuar mínimos locais e convergência lenta):
$ Delta w = -alpha dot phi'(h) dot delta^((n)) dot y^((n-1)) + beta dot Delta w_"ant", quad w <- w + Delta w $

== Estudo dos Resultados Obtidos vs. Dados e Parâmetros

A aplicação final (`iasc_p1/src/main.rs`) foi avaliada sobre o conjunto MNIST (`iasc_p1/OUTPUT_EXEMPLO.md`) com os parâmetros indicados na @tab-p1-params.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Parâmetro*], [*Valor Utilizado*], [*Justificação e Impacto nos Dados*],
    [Dados de Treino / Teste],
    [`10_000` / `1_000`],
    [Subconjunto do MNIST (60k/10k totais), píxeis normalizados de `[0, 255]` para `[0.0, 1.0]` e rótulos em _one-hot_ de dimensão 10.],

    [Topologia (`forma`)],
    [`[784, 64, 10]`],
    [784 entradas ($28 times 28$ píxeis), 1 camada escondida de 64 neurónios e 10 saídas (dígitos 0–9).],

    [Ativação (`phi`)],
    [`Phi::Sigmoide`],
    [Saída em $[0, 1]$ compatível com alvos _one-hot_ e derivada contínua $y(1-y)$.],

    [Hiperparâmetros],
    [`alpha = 0.1`, `beta = 0.5`],
    [Taxa de aprendizagem moderada combinada com momento 0.5 para acelerar a descida de gradiente.],

    [Critério de Paragem],
    [`n_epocas = 10`, `epsilon_max = 1e-5`],
    [Execução de 10 épocas completas (MSE final `0.005500` > `1e-5`).],
  ),
  caption: [Configuração experimental da Parte 1 sobre o dataset MNIST (`OUTPUT_EXEMPLO.md`).],
) <tab-p1-params>

A evolução ao longo das 10 épocas de treino (@tab-p1-mnist) demonstra uma convergência rápida e estável: o MSE médio por amostra desce de `0.043440` (época 1) para `0.005500` (época 10), enquanto a exatidão no conjunto de teste sobe de `81.00%` para `94.10%` (`941/1000`), com um tempo médio de apenas `~1.26s` por época.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (center, center, center, center),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Época*], [*Tempo Gasto (s)*], [*MSE Médio*], [*Exatidão Teste (%)*],
    [1], [1.26], [0.043440], [81.00%],
    [2], [1.26], [0.026157], [82.50%],
    [3], [1.25], [0.017848], [92.30%],
    [4], [1.25], [0.011188], [92.80%],
    [5], [1.24], [0.009342], [93.60%],
    [6], [1.24], [0.008126], [93.90%],
    [7], [1.25], [0.007227], [93.50%],
    [8], [1.28], [0.006547], [94.00%],
    [9], [1.30], [0.005986], [93.90%],
    [10], [1.29], [0.005500], [94.10%],
  ),
  caption: [Evolução do MSE médio de treino e da exatidão no teste ao longo de 10 épocas no MNIST.],
) <tab-p1-mnist>

Analisando a matriz de confusão registada em `OUTPUT_EXEMPLO.md`, verifica-se que o dígito `2` atingiu `100.00%` (`97/97`) e o dígito `0` atingiu `95.88%` (`93/97`). As principais confusões ocorreram em dígitos morfologicamente semelhantes: o dígito `4` (`90.57%`) foi confundido 5 vezes com `8`, o dígito `5` (`90.53%`) foi confundido 4 vezes com `3` e 3 vezes com `8`, e o dígito `8` (`91.86%`) foi confundido 3 vezes com `3`. Estes resultados são consistentes com uma rede MLP de camada escondida única (64 neurónios) treinada com MSE e função sigmoide durante 10 épocas sobre um sexto do conjunto de treino completo. Adicionalmente, todos os 25 testes automatizados da suite (`logic_gate_tests`, `train_tests`, `momentum_tests`, `vbar_tests`) passam sem falhas.

// ==================== 3. PARTE 2 ====================
= Projeto - Parte 2: Aprendizagem por Reforço

== Evolução ao Longo das Entregas

A Parte 2 foi iniciada a 23 de outubro de 2026 após a reestruturação do projeto em subpastas (`iasc_p1/` e `iasc_p2/`) e concluída a 12 de novembro de 2026 ao longo das entregas `p2e1`, `p2e2` e `p2e3` (@tab-p2-timeline).

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Entrega*], [*Período*], [*Marcos de Desenvolvimento*],
    [`p2e1`],
    [23–26 Out],
    [Estrutura base (`ambiente`, `memoria`, `politica`, `aprendizagem` com SARSA, `agente`); testes unitários, inicializadores padrão e aplicação exemplo inicial.],

    [`p2e2`],
    [28 Out–01 Nov],
    [Modularização de `Politica` e `Aprendizagem` como _traits_; `Agente<P, A>` genérico; implementação de `QLearning`; remoção da app de `p2e1` por incompatibilidade e criação de verificação mínima em `main.rs`.],

    [`p2e3`],
    [12 Nov],
    [Aplicação completa de Mundo de Grelha $15 times 15$ com 45 obstáculos em `main.rs`; estatísticas por blocos de episódios, tabela de valores $Q(s, a)$, trajetória ótima em ASCII e `OUTPUT_EXEMPLO.txt`.],
  ),
  caption: [Cronologia da evolução da Parte 2 (`iasc_p2`) ao longo das três entregas.],
) <tab-p2-timeline>

A evolução da Parte 2 destaca-se pela *refatorização orientada a abstrações* ocorrida em `p2e2`. Na entrega `p2e1`, `Politica` e `Aprendizagem` eram tipos concretos (implementando exclusivamente $epsilon$-greedy e SARSA), o que impedia a troca dinâmica de algoritmos. Em `p2e2`, foram extraídas as _traits_ `Politica` (`politica/politica.rs`) e `Aprendizagem` (`aprendizagem/aprendizagem.rs`) utilizando uma estrutura comum `Transicao<'a>` com os campos `(s, a, r, s_linha, a_linha, fim, accoes)`. Essa alteração permitiu tornar `Agente<P: Politica, A: Aprendizagem>` genérico e adicionar `QLearning` sem duplicar o ciclo de treino episódico.

== Relação com o Suporte Teórico

A arquitetura de `iasc_p2` traduz os modelos de *Processos de Decisão Sequencial* e *Aprendizagem por Reforço* (Partes 1 a 3):

- *Interação Agente-Ambiente (`ambiente.rs`, `agente.rs`):* O ciclo episódico segue o modelo formal onde, em cada estado $s$, o agente seleciona uma ação $a$, recebe a recompensa imediata $r$ e transita para $s'$ até atingir um estado terminal (`fim == true`). O retorno cumulativo descontado é $G_t = sum_(i=0)^infinity gamma^i r_(t+i)$ com fator de desconto $gamma in [0, 1]$ (Parte 1).
- *Memória Tabular (`memoria.rs`):* A função de valor de ação $Q(s, a) approx EE[G(s, a)]$ é armazenada numa tabela de dispersão `HashMap<(Estado, Acao), f32>`. Suporta um valor por omissão configurável (`valor_omissao`, neutro `0.0` em `iniciar_default`), possibilitando também inicialização otimista (Parte 2) para incentivar exploração inicial.
- *Dilema Exploração vs. Aproveitamento (`politica/greedy.rs`):* A estratégia $epsilon$-greedy escolhe com probabilidade $1 - epsilon$ a ação sôfrega $a^* = arg max_a Q(s, a)$ (com baralhamento prévio para desempate uniforme não tendencioso) e com probabilidade $epsilon$ uma ação aleatória uniforme (Parte 2, incluindo a referência de $epsilon = 0.1$ de Sutton & Barto, 2020).
- *Métodos de Diferença Temporal (`sarsa.rs`, `q_learning.rs`):* Ambos os algoritmos aplicam a regra de atualização incremental $Q(s, a) <- Q(s, a) + alpha (J - Q(s, a))$ (Parte 3), distinguindo-se na estimativa de retorno alvo $J$ para passos não terminais (nos terminais, $J = r$):
  - *SARSA (On-Policy):* $J = r + gamma dot Q(s', a')$, utilizando a ação $a'$ efetivamente escolhida pela política de comportamento $epsilon$-greedy.
  - *Q-Learning (Off-Policy):* $J = r + gamma dot max_(a^* in A) Q(s', a^*)$, estimando o retorno ótimo independentemente das ações exploratórias executadas.

== Estudo dos Resultados Obtidos vs. Dados e Parâmetros

Na entrega `p2e3`, a biblioteca foi testada num Mundo de Grelha $15 times 15$ (`iasc_p2/src/main.rs` e `iasc_p2/OUTPUT_EXEMPLO.txt`), com início em `(0, 0)`, meta em `(14, 14)`, 45 obstáculos intransponíveis (formando corredores e desvios obrigatórios) e 4 ações cardeais (`Cima`, `Baixo`, `Esquerda`, `Direita`). Os hiperparâmetros configurados foram: `QLearning` com $alpha = 0.2$, $gamma = 0.98$, política `Greedy` com $epsilon = 0.15$, recompensa de meta `+100.0`, penalização por passo `-1.0`, durante `1500` episódios (máximo `500` passos/episódio).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (center, right, right, right, right),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Bloco de Episódios*], [*Passos Médios*], [*Recompensa Média*], [*Taxa Sucesso (%)*], [*Tempo Gasto (s)*],
    [1 .. 150], [244.9], [-162.1], [82.0%], [0.216],
    [151 .. 300], [37.6], [63.4], [100.0%], [0.040],
    [301 .. 450], [34.0], [67.0], [100.0%], [0.030],
    [451 .. 600], [33.8], [67.2], [100.0%], [0.030],
    [601 .. 750], [33.1], [67.9], [100.0%], [0.029],
    [1351 .. 1500], [33.4], [67.6], [100.0%], [0.030],
  ),
  caption: [Evolução do desempenho do agente Q-Learning na grelha $15 times 15$ (`OUTPUT_EXEMPLO.txt`).],
) <tab-p2-grid>

Os números da @tab-p2-grid refletem o comportamento esperado do Q-Learning neste ambiente: nos primeiros 150 episódios o agente ainda está a explorar o labirinto e atinge o limite de passos em 18% dos casos (`82.0%` de sucesso, média de `244.9` passos e recompensa `-162.1`). A partir do segundo bloco (`151..300`), os valores $Q$ já propagaram desde a meta e o sucesso passa para `100.0%`, estabilizando em `~33–34` passos médios devido à taxa de exploração permamente ($epsilon = 0.15$). O treino completo demorou `0.495s`. Em avaliação puramente sôfrega ($epsilon = 0$), a política obtida percorre o caminho ótimo em *28 passos* com recompensa acumulada de `73.0` (`Q(0,0, Direita) = 36.93` até `Q(14,13, Baixo) = 100.00`). Todos os 18 testes unitários da suite `iasc_p2` passam sem erros.

// ==================== 4. PARTE 3 ====================
= Projeto - Parte 3: Raciocínio Automático e Procura Local

== Evolução ao Longo das Entregas

A Parte 3 decorreu entre 17 de novembro e 8 de dezembro de 2026 nas entregas `p3e1`, `p3e2` e `p3e3` (@tab-p3-timeline).

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Entrega*], [*Período*], [*Marcos de Desenvolvimento*],
    [`p3e1`],
    [17 Nov],
    [Interface `Problema<E>` e `Estado`; quatro variantes de Hill Climbing (`hill_climb`, `hill_climb_estocastico`, `hce_unico`, `hill_climb_restart`); adição de `solucao()` e renomeação `problema.rs` → `ambiente.rs`.],

    [`p3e2`],
    [01–06 Dez],
    [`simulated_annealing` e teste `grelha_2d`; problema das N-Rainhas (`problema_rainha.rs`) e introdução das variantes instrumentadas `*_with_stats` + `*Stats`; documentação completa.],

    [`p3e3`],
    [08 Dez],
    [Gerador Procedural de Dungeons (`problema_dungeon.rs`) com penalização de sobreposição, quadrantes vazios e comprimento de Árvore Geradora Mínima (MST); `OUTPUT_EXEMPLO.txt`.],
  ),
  caption: [Cronologia da evolução da Parte 3 (`iasc_p3`) ao longo das três entregas.],
) <tab-p3-timeline>

Na entrega `p3e1`, a biblioteca começou por separar a definição do domínio (`ambiente.rs`, inicialmente `problema.rs`) dos algoritmos de procura, introduzindo o método `solucao(&self, estado: &E) -> bool` na _trait_ `Problema<E>`, essencial para permitir a paragem antecipada no `hill_climb_restart`. Na entrega `p3e2`, além do `simulated_annealing` e da aplicação `problema_rainha`, todos os algoritmos foram duplicados em variantes `*_with_stats` para não penalizar com clones de trajetória as execuções em produção. Finalmente, `p3e3` introduziu um problema de otimização combinatória geométrica mais exigente (`problema_dungeon.rs`) em `src/main.rs`.

== Relação com o Suporte Teórico

A biblioteca `iasc_p3` concretiza os conceitos de *Raciocínio Automático para Otimização* (Slides `06 - Raciocínio automático`, Partes 4 e 5, e Russell & Norvig, 2010):

- *Espaço de Estados e Relevo de Avaliação (`ambiente.rs`):* Em problemas de otimização de grande dimensão combinatória, a procura exaustiva é inviável, recorrendo-se à procura local sobre uma vizinhança $N(s)$ e uma função de avaliação heurística $f(s)$ (Parte 4). A biblioteca adota a convenção de maximização, convertendo problemas de minimização de custo $c(s)$ em $f(s) = -c(s)$.
- *Variantes de Hill Climbing (`hill_climb.rs`, `hill_climb_estocastico.rs`, `hce_unico.rs`, `hill_climb_restart.rs`):*
  - *Steepest-Ascent (`hill_climb`):* Avalia toda a vizinhança $N(s)$ e seleciona $s' = arg max_(x in N(s)) f(x)$ se $f(s') > f(s)$. Sofre de estagnação em máximos locais, planícies e cristas.
  - *Estocástico (`hill_climb_estocastico`) e First-Choice (`hce_unico`):* O primeiro filtra todos os sucessores com melhoria estrita e sorteia uniformemente; o segundo baralha $N(s)$ e aceita o primeiro sucessor melhorante, reduzindo o número de avaliações em vizinhanças grandes.
  - *Random-Restart (`hill_climb_restart`):* Executa múltiplas subidas independentes a partir de `estado_inicial()`, alcançando completude probabilística se `estado_inicial()` amostrar diferentes bacias de atração.
- *Simulated Annealing (`simulated_annealing.rs`):* Inspirado na têmpera metalúrgica (Parte 5), aceita melhorias ($Delta E = f(s') - f(s) > 0$) com probabilidade 1 e degradações ($Delta E <= 0$) com probabilidade de Metropolis $P(Delta E, T) = exp(Delta E / T)$, governada por um escalonamento de temperatura $T = f_T(t)$. A temperatura elevada promove exploração global no início, convergindo para comportamento guloso quando $T -> 0^+$.

== Estudo dos Resultados Obtidos vs. Dados e Parâmetros

A biblioteca foi aplicada em dois domínios:
1. *Problema das N-Rainhas (`problema_rainha.rs`):* Estado representado como vetor de comprimento `max_x` (1 rainha por coluna, eliminando colisões verticais por construção), vizinhança de tamanho `max_x * (max_y - 1)` e função de avaliação igual ao simétrico das colisões horizontais e diagonais.
2. *Gerador Procedural de Dungeons (`problema_dungeon.rs` / `main.rs`):* Posicionamento de `num_salas` retangulares numa grelha `largura` $times$ `altura`, com vizinhança gerada por deslocamentos cardeais de 1 ou 2 células e função objetivo composta por três penalizações: sobreposição entre salas (com margem de 1 célula), quadrantes vazios e comprimento excedente da Árvore Geradora Mínima (MST) que liga os centros das salas.

Na execução registada em `iasc_p3/OUTPUT_EXEMPLO.txt`, aplicou-se `SimulatedAnnealing` com escalonamento exponencial $f_T(t) = 25.0 times 0.995^t$ (`t_max = 3000` em `main.rs`) numa grelha `80 x 40` com `Salas: 30`. O algoritmo convergiu antecipadamente ao atingir uma solução válida (`avaliar = -0.00`) após *696 iterações*, registando:
- *Movimentos aceites positivos ($Delta E > 0$):* `50`
- *Movimentos aceites negativos ($Delta E < 0$):* `1`
- *Movimentos rejeitados:* `227`
- *Decaimento da temperatura:* `25.0000` $->$ `0.7673`
- *Qualidade final:* `0` sobreposições (com margem) e comprimento total de corredores MST de `271` células.

Com $T_0 = 25.0$ e taxa `0.995`, o algoritmo conseguiu escapar às configurações iniciais piores na fase inicial e convergir para uma solução válida bastante antes do limite de 3000 iterações.

// ==================== 5. REVISÃO CRÍTICA ====================
= Revisão do Projeto Realizado

Ao rever o código produzido nas três partes após as entregas, ficaram claros alguns problemas concretos, limitações de desempenho e escolhas de desenho que poderiam ter sido feitas de outra forma.

== Parte 1 (`iasc_p1`): Redes Neuronais Artificiais

1. *Pesos iniciais sem escala por dimensão de entrada (`iasc_p1/src/neuronio.rs:69`):* Em `Neuronio::iniciar`, os pesos são gerados uniformemente em `[-1.0, 1.0]`, sem ter em conta o número de entradas $d$. Numa camada larga como a entrada do MNIST ($d = 784$), a variância de $h = w dot x + b$ cresce com $d$ e empurra a `Sigmoide` para zonas planas onde $phi'(h) approx 0$, abrandando o treino. O ideal seria usar inicialização escalada (_Xavier/Glorot_ com variância $1/d$ para `Sigmoide`/`Tanh`, e _He/Kaiming_ com variância $2/d$ para `Relu`).

2. *Mesma função de ativação em toda a rede (`iasc_p1/src/rede.rs:57`):* A assinatura `RedeNeuronal::iniciar(forma: &[usize], phi: Phi)` obriga todas as camadas a partilhar o mesmo `Phi`. Isso impede combinações comuns como `Relu` nas camadas escondidas com `Sigmoide` ou `Softmax` à saída, além de manter MSE + `Sigmoide` no MNIST em vez de `Softmax` com entropia cruzada (_Cross-Entropy_). Bastaria aceitar um par `(usize, Phi)` por camada (ex.: `camadas: &[(usize, Phi)]`) e parametrizar a função de perda.

3. *Treino sem baralhamento e critério de paragem inconsistente (`rede.rs:244-255`):* `RedeNeuronal::treinar` percorre as amostras sempre pela mesma ordem entre épocas e verifica `epsilon < epsilon_max` com o *máximo* erro quadrático (`f64::max`), enquanto `main.rs` acompanha o *MSE médio*. Baralhar os índices a cada época, suportar _mini-batches_ e alinhar o critério de paragem pelo erro médio resolveria ambos os pontos.

== Parte 2 (`iasc_p2`): Aprendizagem por Reforço

1. *Seleção desnecessária de $a'$ em `Agente::treinar_episodio` (`iasc_p2/src/agente.rs:98-105`):* O ciclo executa `let a_linha = self.selecionar_acao(&s_linha);` em todas as iterações, mesmo quando `fim == true` ou quando se usa `QLearning` (que nem lê `a_linha`). Como `Greedy::accao_sofrega` aloca e baralha um `Vec<Acao>` em cada chamada, isto gera trabalho desnecessário. Além disso, `treinar_episodio` não impõe um limite de passos próprio, podendo entrar em ciclo infinito num ambiente mal definido. Seria mais limpo calcular `a_linha` apenas quando necessário, evitar a alocação do `Vec` (contando empates ou usando um array fixo) e adicionar `max_passos: Option<usize>`.

2. *Estado representado por `String` (`iasc_p2/src/ambiente.rs` e `memoria.rs:70`):* Cada consulta em `Memoria::q(&self, s: &Estado, a: Acao)` clona uma `String` para aceder ao `HashMap`. Tornar `Estado` um tipo genérico `E: Eq + Hash + Clone` (ou usar inteiros/tuplos) evitaria estas alocações no ciclo de treino.

3. *Falta de comparação SARSA vs. Q-Learning em `main.rs`:* Apesar de `p2e2` ter preparado a biblioteca para trocar de algoritmo, em `p2e3` (`main.rs` e `OUTPUT_EXEMPLO.txt`) só foi corrido `QLearning`. Faltou incluir um cenário comparativo (como o _Cliff Walking_) para mostrar na prática a diferença entre _on-policy_ e _off-policy_.

== Parte 3 (`iasc_p3`): Raciocínio Automático e Procura Local

1. *Falha no teste `grelha_2d` por omissão das planícies (`simulated_annealing.rs:154-164` e `261`):* Ao correr `cargo test --manifest-path iasc_p3/Cargo.toml`, o teste `algoritmos::simulated_annealing::hill_climb_tests::grelha_2d` falha (por exemplo, `left: 673, right: 675` na linha 261). Isto acontece porque na linha 159 `simulated_annealing_with_stats` tem `if delta_e != 0.0 { stats.n_aceites_pior += 1; }` para não contar movimentos em planície ($Delta E = 0$) como piores, mas a invariante da linha 262 soma apenas `n_aceites_melhor + n_aceites_pior + n_rejeicoes == seq_temperaturas.len()`. Acrescentar um contador `n_aceites_neutro` em `SAStats` (ou ajustar a invariante) corrige o erro.

2. *Inicialização com `NEG_INFINITY` em `hill_climb` e `hill_climb_restart` (`hill_climb.rs:34`, `hill_climb_restart.rs:38-39`):* `hill_climb` arranca com `valor_estado = f64::NEG_INFINITY` em vez de `problema.avaliar(&estado)`, o que força a aceitar qualquer vizinho na primeira iteração mesmo que piore o estado inicial. O mesmo acontece em `hill_climb_restart` com `valor_melhor_estado = f64::NEG_INFINITY`, além de não verificar `problema.solucao(&melhor_estado)` antes de iniciar os reinícios, podendo sobrescrever uma solução já encontrada.

3. *Erro de copy-paste nos limites de `grelha_2d` (`hill_climb.rs:148`, `simulated_annealing.rs:211`):* Dentro do ciclo `for y in ...`, os testes verificam `!(1..self.ambiente.max_y as i64).contains(&x)` em vez de `.contains(&y)`. Também faria sentido mover `Grelha2dProb` para um módulo comum de testes em vez de o duplicar pelos cinco ficheiros.

4. *Geração de toda a vizinhança no Simulated Annealing (`simulated_annealing.rs:52-53`):* Em cada iteração `t`, `simulated_annealing` chama `problema.sucessores(&estado)` e constrói o `Vec<E>` inteiro só para sortear um elemento com `.choose()`. No `problema_dungeon` com 30 salas, isto clona ~240 vetores por iteração para aproveitar apenas um. Um método opcional `sucessor_aleatorio(&self, estado: &E) -> Option<E>` na _trait_ `Problema<E>` (com implementação padrão via `sucessores`) baixava o custo por iteração de $O(|N(s)|)$ para $O(1)$.

5. *Cabeçalho desatualizado em `iasc_p3/OUTPUT_EXEMPLO.txt`:* O cabeçalho do ficheiro diz `num_salas: 15`, mas a linha 13 imprime `Salas: 30` (que é o valor em `main.rs:8`). A solução é atualizar o cabeçalho ou imprimir a configuração diretamente a partir de `main.rs`, como já acontece nas Partes 1 e 2.

#figure(
  table(
    columns: (auto, auto, 1fr, auto),
    align: (left, left, left, left),
    stroke: 0.5pt + luma(180),
    fill: (x, y) => if y == 0 { rgb("#1a365d").lighten(88%) } else { white },
    [*Parte*], [*Ficheiro / Entrega*], [*Problema Identificado*], [*Estado*],
    [P1], [`neuronio.rs:69`], [Pesos iniciais em `[-1, 1]` sem escala por fan-in $d$.], [A melhorar],
    [P1], [`rede.rs:57`], [`Phi` única partilhada por todas as camadas; sem Softmax/CE.], [A melhorar],
    [P1],
    [`vbar_tests.rs` (`p1e2`)],
    [Experiência de contagem de barras $100 times 100$ abandonada.],
    [Resolvido (MNIST)],

    [P2], [`agente.rs:99`], [Cálculo incondicional de `a_linha` e sem `max_passos`.], [A melhorar],
    [P2], [`main.rs` (`p2e2`)], [Remoção da app de `p2e1` após refatorização para traits.], [Resolvido (`p2e3`)],
    [P3],
    [`simulated_annealing.rs:159`],
    [Planícies ($Delta E = 0$) omitidas em `SAStats` $->$ teste falha.],
    [Por corrigir (`p3e3`)],

    [P3],
    [`hill_climb.rs:34`, `restart:39`],
    [Inicialização de valor com `NEG_INFINITY` em vez de `avaliar`.],
    [Por corrigir (`p3e3`)],

    [P3],
    [`hill_climb.rs:148`, `sa.rs:211`],
    [Verificação de limites usa `&x` dentro do ciclo de `y`.],
    [Por corrigir (`p3e3`)],

    [P3],
    [`simulated_annealing.rs:52`],
    [Geração completa de `sucessores` para escolher 1 vizinho.],
    [Otimização futura],
  ),
  caption: [Resumo dos problemas, bugs e pontos de melhoria identificados nas três partes.],
) <tab-revisao>

// ==================== 6. CONCLUSÃO ====================
= Conclusão

O desenvolvimento progressivo das três partes do projeto de IASC permitiu consolidar, na prática e em Rust, três paradigmas complemetares da Inteligência Artificial:

1. *Aprendizagem Supervisionada Conexionista (Parte 1):* Implementar de raiz um MLP com retropropagação e momento mostrou na prática o papel da diferenciação analítica, do estado guardado por camada e dos hiperparâmetros ($alpha$, $beta$) na convergência, chegando a `94.10%` de exatidão num subconjunto do MNIST.
2. *Aprendizagem por Reforço Tabular (Parte 2):* A passagem de estruturas rígidas (`p2e1`) para uma arquitetura baseada em _traits_ (`p2e2`) facilitou a separação entre política de exploração (`Greedy`) e regra de atualização (`Sarsa` vs. `QLearning`), convergindo para a política ótima no Mundo de Grelha $15 times 15$ em menos de meio segundo.
3. *Otimização e Procura Local (Parte 3):* A implementação de várias variantes de _Hill Climbing_ e de _Simulated Annealing_ sobre a abstração `Problema<E>` evidenciou o equilíbrio entre exploração e aproveitamento em problemas combinatórios como as N-Rainhas e a geração procedural de masmorras com Árvore Geradora Mínima.

A revisão feita no final mostrou também que a qualidade do código não depende só de traduzir bem as fórmulas dos algoritmos, mas igualmente de cuidar dos invariantes nos testes, das inicializações, da escolha dos tipos de dados e da consistência entre código e saídas de exemplo.

// ==================== REFERÊNCIAS ====================
= Referências Bibliográficas

- Morgado, L. (2026). *Redes Neuronais Artificiais (Partes 1 a 4)*. Slides da unidade curricular de Inteligência Artificial e Sistemas Cognitivos, ISEL-DEI.
- Morgado, L. (2026). *Processos de Decisão Sequencial*. Slides da unidade curricular de Inteligência Artificial e Sistemas Cognitivos, ISEL-DEI.
- Morgado, L. (2026). *Aprendizagem por Reforço (Partes 1 a 5)*. Slides da unidade curricular de Inteligência Artificial e Sistemas Cognitivos, ISEL-DEI.
- Morgado, L. (2026). *Raciocínio Automático (Partes 1 a 5)*. Slides da unidade curricular de Inteligência Artificial e Sistemas Cognitivos, ISEL-DEI.
- Sutton, R. S., & Barto, A. G. (2020). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Russell, S., & Norvig, P. (2010). *Artificial Intelligence: A Modern Approach* (3rd ed.). Prentice Hall.
