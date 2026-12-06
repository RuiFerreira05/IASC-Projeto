/*!
Abstração do problema e representação de estados para algoritmos de procura local.

Na formulação de um problema de procura local, o domínio é modelado independentemente
do algoritmo de otimização através de duas interfaces fundamentais:
- Estado: Representação de uma configuração candidata no espaço de estados.
- Problema: Define o estado inicial, a relação de vizinhança (sucessores),
  a função de avaliação heurística (objetivo) e o critério de verificação de solução.
*/

use std::fmt::Debug;

/**
Interface (trait) que define a formulação de um problema de procura local e otimização.

Os algoritmos da biblioteca interagem exclusivamente com esta abstração, assumindo uma
convenção de maximização sobre a função avaliar.
*/
pub trait Problema<E: Estado> {
    /**
    Gera e retorna um estado inicial s_0 no espaço de estados.

    Em algoritmos com componente estocástica ou reinícios aleatórios (como hill_climb_restart),
    este método deve idealmente produzir configurações iniciais distintas (por exemplo, por amostragem uniforme)
    para permitir a exploração de diferentes bacias de atração.
    */
    fn estado_inicial(&self) -> E;

    /**
    Gera o conjunto de estados vizinhos N(s) acessíveis a partir de estado.

    Representa a vizinhança imediata resultante da aplicação dos operadores de transição
    elementares do problema.
    */
    fn sucessores(&self, estado: &E) -> Vec<E>;

    /**
    Calcula o valor da função objetivo (qualidade/heurística) para o estado fornecido.

    Convenção: valores maiores indicam melhores estados (maximização). Em problemas
    formulados originalmente como minimização de custo c(s) (por exemplo, número de colisões),
    esta função deve retornar -c(s).
    */
    fn avaliar(&self, estado: &E) -> f64;

    /**
    Verifica se o estado satisfaz o critério de solução ótima ou objetivo do problema.

    Retorna true se o estado for uma solução válida/global, ou false caso contrário.
    */
    fn solucao(&self, estado: &E) -> bool;
}

/**
Interface marcadora (marker trait) para representações de estado em procura local.

Exige implementação de Debug (para inspeção e registo de resultados) e Clone
(para duplicação de estados durante a geração de sucessores e registo de trajetórias).
*/
pub trait Estado: Debug + Clone {}
