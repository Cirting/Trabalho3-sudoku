# Raciocínio neuro-simbólico aplicado ao Sudoku

*[English version](ANALISE_en.md)*

- **Equipe:** Busnassum Mauricio Sambú, Cirus Alexandre Tinga e Paulo Ricardo Lima de Souza.
- **Disciplina:** Fundamentos de IA, ICOMP/UFAM.
- **Repositório:** [Trabalho3-sudoku](https://github.com/Cirting/Trabalho3-sudoku).

## 1. Contexto e abordagens

Uma casa do Sudoku está ligada à sua linha, à sua coluna e ao seu bloco. Preencher um número muda as possibilidades de várias outras casas, inclusive de casas que ainda estão vazias. Por isso, a tarefa permite observar como diferentes modelos incorporam as mesmas restrições e como lidam com estados que satisfazem apenas parte delas. A base de conhecimento (KB) usa um literal por combinação de linha, coluna e número. A presença de pelo menos um número e as exclusões por pares impõem exatamente um valor para cada grupo de R1–R4. As pistas formam cláusulas unitárias, identificadas como R5. O 4×4 possui 64 variáveis e 448 cláusulas antes de adicionar pistas. Das 448, 384 são distintas: pares de casas do mesmo bloco que também dividem linha ou coluna aparecem duas vezes. Isso não muda as soluções. A KB foi conferida com o MiniSat: sem pistas ela admite exatamente 288 modelos, o número de grades 4×4 válidas, e a resposta coincide com o contador de soluções nos 30 tabuleiros.

O LTN representa valores de verdade contínuos com sigmoides. A satisfação das quatro regras estruturais é agregada na função de perda, que acrescenta uma penalidade para pistas incompatíveis com o estado contínuo. O Adam ajusta o tensor de parâmetros. A extração toma o maior valor em cada casa e preserva as pistas fixas. Uma satisfação fuzzy alta é informativa durante o treinamento, mas a aprovação do tabuleiro extraído depende da verificação discreta das cláusulas. Isso torna possível acompanhar tanto a qualidade do estado contínuo quanto o resultado que o usuário efetivamente recebe.

O LBM atribui energia a configurações binárias. No artigo de referência (Tran et al.), a LBM parte de uma máquina de Boltzmann restrita, com unidades ocultas. Aqui, como pede o enunciado, usamos só a energia das cláusulas sobre as variáveis do tabuleiro. Cada cláusula contribui com o produto dos complementos dos valores dos seus literais, e sua energia é a soma ponderada dessas contribuições. O simulated annealing propõe mudanças locais e aceita algumas subidas de energia conforme a temperatura. O modelo é generativo porque pode partir de uma configuração aleatória e amostrar candidatos favorecidos pela energia lógica, inclusive sem receber um tabuleiro resolvido. O laço inspirado em MaxSAT observa a resposta dos solvers, identifica cláusulas violadas, relaxa uma pista selecionada e chama o mesmo solver novamente. Nesse ciclo, a KB estrutural permanece obrigatória. Degree usa a frequência da casa nas violações, random escolhe entre as candidatas com seed fixa e greedy avalia o efeito de testar cada reset.

## 2. Protocolo e resultados 4×4

O benchmark reúne dez tabuleiros por dificuldade. Seis vieram da amostra original e 24 foram gerados com solução única. Entre os originais, os índices 2 e 4 são inconsistentes e o índice 5 admite duas soluções. Os índices começam em zero. Nos arquivos de dados, os níveis fácil, médio e difícil aparecem como easy, medium e hard. Para cada tabuleiro foram usadas as sementes 0, 1 e 2 em oito configurações: dois métodos isolados e seis combinações dos dois solvers com as três heurísticas de reparo. Isso totaliza 720 execuções, das quais 620 satisfizeram todas as pistas originais, 55 resolveram apenas a KB relaxada, 40 terminaram com violações e cinco atingiram o limite de 120 segundos.

Cada taxa usa o total de tentativas do grupo. A média de tempo inclui as execuções cortadas pelo limite de tempo, enquanto médias de violações, reparos e iterações usam as métricas disponíveis. A variância é amostral. Uma época de Adam e um passo de Metropolis têm custos diferentes, por isso as iterações são registradas com a unidade correspondente. O benchmark foi retomado de um checkpoint. A carga de CPU variou entre lotes, inclusive por concorrência com a suíte de testes e o bônus, de modo que os tempos são descritivos e dependem do ambiente. O aquecimento inicial dos trabalhadores fica fora da duração do solver.

|Nível|Método|N|Orig. %|Total %|Tempo (s)|Var. (s²)|Viol.|
|---|---|---|---|---|---|---|---|
|fácil|LTN|30|93,33|93,33|2,50|52,85|1,00|
|fácil|LBM|30|100,00|100,00|1,15|0,06|0,00|
|fácil|LTN + MaxSAT|90|96,67|100,00|2,91|82,15|0,00|
|fácil|LBM + MaxSAT|90|100,00|100,00|1,15|0,08|0,00|
|médio|LTN|30|66,67|66,67|12,87|360,11|2,93|
|médio|LBM|30|90,00|90,00|2,69|8,10|0,67|
|médio|LTN + MaxSAT|90|76,67|92,22|20,49|959,90|0,34|
|médio|LBM + MaxSAT|90|90,00|100,00|2,76|9,94|0,00|
|difícil|LTN|30|66,67|66,67|19,56|881,42|2,60|
|difícil|LBM|30|90,00|90,00|6,81|19,14|0,67|
|difícil|LTN + MaxSAT|90|66,67|88,89|22,99|1220,19|0,48|
|difícil|LBM + MaxSAT|90|90,00|100,00|7,44|29,67|0,00|

Orig. é a taxa que satisfaz a KB original. Total inclui a KB relaxada. Viol. é a média de violações residuais na KB ativa. As células ficam preenchidas na saída final dos dois solvers, e a avaliação compara o tabuleiro extraído com a KB. Uma saída com zero violações ativas pode ainda contrariar pistas do problema original. Além da tabela, os registros por execução conservam a seed, o tabuleiro, as pistas alteradas e a contagem de violações originais. Os arquivos [results.csv](../resultados/4x4/results.csv) e [results.summary.csv](../resultados/4x4/results.summary.csv) incluem a quantidade de épocas ou passos e as demais médias e variâncias.

|Método|Heurística|Orig.|Relax.|Falha|Limite de tempo|Reparos médios|
|---|---|---|---|---|---|---|
|LTN + MaxSAT|degree|73|13|3|1|0,27|
|LTN + MaxSAT|random|70|12|5|3|0,26|
|LTN + MaxSAT|greedy|73|12|4|1|0,27|
|LBM + MaxSAT|degree|84|6|0|0|0,07|
|LBM + MaxSAT|random|84|6|0|0|0,10|
|LBM + MaxSAT|greedy|84|6|0|0|0,07|

No LTN, degree obteve 86 sucessos em 90, greedy obteve 85 e random obteve 82. A diferença entre degree e greedy equivale a uma tentativa nesta amostra e não estabelece superioridade geral. As três heurísticas do LBM chegaram a 90 sucessos com a KB ativa e a 84 com a KB original. Esse é o máximo possível com todas as pistas, pois 6 das 90 execuções de cada configuração usam tabuleiros sem solução. Nas 84 com solução, o LBM isolado resolveu todas (100%) e o LTN isolado, 68 (80,95%). No LBM, a escolha da heurística pode mudar quais pistas são removidas e quantas chamadas são necessárias, mesmo quando a taxa final é igual. A comparação detalhada por dificuldade está em [results.summary_heuristics.csv](../resultados/4x4/results.summary_heuristics.csv).

## 3. Comparação par a par e discussão

### 3.1 As cinco perguntas da comparação LTN × LBM

Cada tabuleiro foi resolvido pelos dois métodos isolados com a mesma seed, o que forma 90 pares.

#### Pergunta 1. Solução idêntica?

**Sim, em 67 dos 68 pares em que os dois resolveram.** A exceção é o tabuleiro 5 na seed 0, com 12 células diferentes: ele admite duas soluções e cada método encontrou uma.

Tabuleiro × células diferentes. (L) indica que só o LTN falhou, e (X), que os dois falharam.

|Tabuleiro|Nível|Seed 0|Seed 1|Seed 2|
|---|---|---|---|---|
|1|fácil|3 (L)|0|0|
|2|médio|6 (X)|0 (X)|5 (X)|
|4|difícil|5 (X)|6 (X)|5 (X)|
|5|difícil|12|0|0|
|7|fácil|0|2 (L)|0|
|14|médio|5 (L)|3 (L)|0|
|15|médio|0|3 (L)|0|
|16|médio|0|2 (L)|0|
|21|médio|6 (L)|6 (L)|4 (L)|
|23|difícil|3 (L)|0|6 (L)|
|28|difícil|0|6 (L)|6 (L)|
|29|difícil|2 (L)|5 (L)|3 (L)|
|Demais 18|todos|0|0|0|

Dos 68 pares em que ambos os solvers isolados resolveram, 67 produziram soluções idênticas. A comparação célula a célula está registrada em [results.pairwise.csv](../resultados/4x4/results.pairwise.csv), que inclui a coluna cells_diff para cada par com duas saídas. Um tabuleiro coincidente pode ser inválido para ambos, como ocorreu uma vez no nível médio. Por isso, a identidade da saída foi separada da identidade entre soluções válidas. A existência de uma instância com duas soluções também permite que duas respostas diferentes satisfaçam as mesmas pistas.

#### Pergunta 2. Qual convergiu primeiro?

**Em tempo médio, o LBM, nos três níveis, e a diferença cresce do fácil para o médio e o difícil. Na contagem de pares, o LTN terminou primeiro na maioria.**

A média do LBM isolado foi menor nos três níveis, com 1,15 s, 2,69 s e 6,81 s, ante 2,50 s, 12,87 s e 19,56 s do LTN. A contagem da primeira convergência dá outra perspectiva. O LTN terminou primeiro em 26 pares fáceis, 17 médios e 18 difíceis. O LBM terminou primeiro em 4, 10 e 9 pares, respectivamente, considerando também os casos em que só ele resolveu. As duas leituras são compatíveis com uma distribuição assimétrica. O LTN foi rápido em muitos casos que resolveu, mas as tentativas longas elevaram sua média. No protocolo, diferenças curtas de tempo podem depender da carga da máquina, portanto o resultado temporal deve ser interpretado junto da concordância de resolução.

**Efeito da temperatura inicial do LBM.** A contagem de pares depende de um parâmetro do LBM. Em um teste à parte, o LTN e o LBM com cinco temperaturas iniciais rodaram em sequência, nos mesmos 30 tabuleiros e três seeds. Só a temperatura inicial mudou; a final (0,5), o limite de passos e as três tentativas continuaram iguais. A temperatura 50 é a do benchmark.

|Temperatura inicial|Resolvidas (de 84 com solução)|Passos, mediana|Tempo, mediana (s)|LBM primeiro|LTN primeiro|Nenhum|
|---|---|---|---|---|---|---|
|50|84|7.106|0,73|27|57|6|
|30|84|5.254|0,53|48|36|6|
|20|83|3.621|0,36|75|8|7|
|10|83|1.174|0,12|73|10|7|
|5|67|646|0,07|55|23|12|

As medianas usam só as execuções resolvidas. "LBM primeiro" e "LTN primeiro" contam os 90 pares, inclusive aqueles em que só um dos dois resolveu. O LTN resolveu 68, com mediana de 0,58 s.

![Execuções resolvidas e mediana de passos do LBM por temperatura inicial](../resultados/temperatura/temperatura.png)

Há um equilíbrio entre velocidade e acerto. Com 50, o LBM resolve tudo, mas gasta muitos passos aceitando quase qualquer mudança. Entre 30 e 10, ele fica mais rápido e perde no máximo uma execução. Com 5, esfria cedo demais: é o mais rápido quando acerta, mas fica preso com mais frequência e cai para 67. A vantagem do LTN na contagem de pares, portanto, vem em parte da temperatura escolhida para o LBM.

Os pares com temperatura 50 não repetem exatamente a contagem do benchmark (27 e 57, contra 23 e 61) porque dependem do tempo medido, e o teste rodou em outra máquina. Os passos e os acertos foram os mesmos. Como o teste usou os tabuleiros do benchmark, ele mostra a tendência, e não a melhor temperatura para qualquer Sudoku. Código em [temperatura.py](../sudoku/temperatura.py) e dados em [results_temperatura.summary.csv](../resultados/temperatura/results_temperatura.summary.csv).

#### Pergunta 3. Estabilidade

**O LTN varia mais entre seeds.** Ele mudou de sucesso para falha, ou o contrário, em 7 dos 30 tabuleiros, e o LBM em nenhum. A variância entre seeds, em média por tabuleiro:

|Método|Variância do tempo (s²)|Variância das violações|
|---|---|---|
|LTN|177,76|12,04|
|LBM|4,96|0,09|

A estabilidade foi calculada agrupando as três seeds por tabuleiro, método e heurística. Entre os métodos isolados, cada solver apresentou mais de uma solução válida em um dos 30 tabuleiros. Entre os reparadores, 22 grupos tabuleiro–heurística do LTN e nove do LBM apresentaram múltiplas soluções válidas para suas respectivas KBs ativas. Essas contagens incluem soluções após relaxamento e devem ser lidas ao lado da preservação das pistas. A variação entre seeds também aparece nas durações, violações e iterações por tabuleiro, no arquivo [results.stability.csv](../resultados/4x4/results.stability.csv). Um método pode devolver sempre o mesmo tabuleiro quando converge e ainda apresentar falhas em outras seeds.

#### Pergunta 4. Qualidade e concordância

**Quando ambos resolvem, as soluções são igualmente válidas. Quando o LBM falha, o LTN também falha, mas o contrário não vale.** Matriz de concordância dos 90 pares:

||LBM resolve|LBM falha|
|---|---|---|
|**LTN resolve**|68|0|
|**LTN falha**|16|6|

Por dificuldade, com 30 pares em cada linha:

|Nível|Ambos válidos|Iguais válidos|Só LTN|Só LBM|Ambos falham|
|---|---|---|---|---|---|
|fácil|28|28|0|2|0|
|médio|20|20|0|7|3|
|difícil|20|19|0|7|3|

O LTN teve vantagem de tempo em numerosos pares com duas soluções válidas. O LBM apresentou maior taxa de resolução original (84 de 90 contra 68 de 90) e resolveu sete casos médios e sete difíceis em que o LTN falhou. Os seis casos em que ambos falharam correspondem às duas entradas inconsistentes sob as três seeds. Nelas, nenhuma atribuição consegue preservar todas as pistas. O ganho bruto do MaxSAT foi maior no LTN quando se aceita a KB relaxada: 75,56% para 93,70%, contra 93,33% para 100% no LBM. Se o critério exigir todas as pistas originais, o ganho cai para 4,44 pontos percentuais no LTN e zero no LBM.

#### Pergunta 5. Padrão de erro

**Os dois erram em linhas, colunas e blocos (R2, R3 e R4), com leve predomínio da coluna, e nunca em R1 no tabuleiro final.** Antes da extração, os dois também violam R1, e no LTN ela é a regra mais violada (seção 4). No LBM, todas as falhas vêm dos dois tabuleiros sem solução.

Nos métodos isolados, a coluna (R3) acumulou o maior número de violações. Para o LTN, as contagens totais em R2, R3 e R4 foram 64, 70 e 62. No LBM foram 12, 16 e 12. A extração discreta preenche cada casa com um valor e preserva as pistas fixas, o que explica a ausência de violações R1 e R5 nesses resultados isolados. Os erros remanescentes concentram-se na coordenação dos valores entre casas. Nos casos resolvidos após reparo, violações de R5 da KB original medem o custo de alterar pistas e devem ser distinguidas de falhas de linha, coluna ou bloco.

### 3.2 Discussão geral

A otimização fuzzy pode estabilizar em regiões em que os graus de verdade não produzem uma atribuição discreta válida. O annealing também pode ficar em configurações de energia positiva se o orçamento expirar ou se a temperatura baixar antes de encontrar movimentos úteis. No reparo, uma pista ligada a muitas cláusulas violadas pode estar correta. Relaxá-la abre novas possibilidades, mas é uma intervenção que deve permanecer visível no histórico. A amostra pequena por dificuldade e o conjunto reduzido de seeds limitam a generalização desses resultados. A geração dos tabuleiros adicionais usa um verificador de unicidade fora das medições, e as soluções reportadas são produzidas pelos métodos avaliados.

#### 6. Quando o LTN foi melhor?

Em velocidade, quando converge: ele terminou primeiro em 61 dos 90 pares. Nesses casos bastam algumas dezenas ou centenas de épocas. Não houve par em que só o LTN resolvesse. Sua vantagem não medida aqui é ser diferenciável, o que permite acoplá-lo a uma rede neural.

#### 7. Quando o LBM foi melhor?

Em taxa de resolução e em estabilidade: resolveu todas as 84 execuções com solução, contra 68 do LTN. A amostragem aceita subidas de energia e recomeça até três vezes, o que permite sair de mínimos locais. O LTN fazia uma única tentativa de 2000 épocas. A seção 4 mostra que boa parte da diferença vem daí.

#### 8. Qual heurística teve melhor desempenho?

Degree e greedy empataram na prática. No LTN, degree obteve 86 sucessos, greedy 85 e random 82. Nos dois tabuleiros sem solução, com o LBM, degree e greedy soltaram 1 pista, que é o mínimo segundo o RC2, e random soltou 1,5 em média. Como dois tabuleiros são poucos, repetimos a comparação em outros oito sem solução (seção 4), e a diferença não se manteve: com o LBM, as três soltaram entre 1,00 e 1,04 pista. Nesses tabuleiros pequenos, portanto, os dados não apontam uma heurística melhor.

#### 9. Qual método se beneficia mais do MaxSAT?

O LTN, se bastar satisfazer a KB relaxada: 75,56% para 93,70%, contra 93,33% para 100% no LBM. Parte desse ganho, porém, vem de soltar pistas corretas. Em 41 execuções de tabuleiros que tinham solução, o LTN travou e o laço relaxou pistas sem necessidade. Em 26 delas, a solução final contrariou alguma pista original; em 12, ela coincidiu com as pistas mesmo assim; e três terminaram com violações. No LBM isso não ocorreu, e o reparo só atuou nos tabuleiros sem solução.

#### 10. O LBM gera soluções a partir do vazio?

Sim. Com 30 sementes e nenhuma pista, gerou 30 grades válidas, todas diferentes, em 11.861 passos em média. Isso ilustra o caráter generativo: a energia é zero exatamente nas grades válidas, e a amostragem chega a elas sem exemplos resolvidos. O teste não mostra que a amostragem seja uniforme entre as 288 grades.

#### 11. Limitações

- **LTN:** depende do ponto de partida e do operador existencial, e cada tentativa que trava consome todas as épocas.
- **LBM:** depende da temperatura, do número de passos e do tipo de movimento, o que pesa no 9×9 (seção 6.2).
- **Reparo:** não distingue um tabuleiro sem solução de um solver que travou.

## 4. Estratégias extras de raciocínio

Este experimento é posterior ao benchmark principal e não altera seus resultados. Foi rodado em outra máquina, com os mesmos 30 tabuleiros e três seeds. O LTN repetiu os mesmos sucessos e falhas nas 90 execuções, mas os tempos não devem ser comparados com os da seção 2. Código em [estrategias.py](../sudoku/estrategias.py) e dados em [results_estrategias.csv](../resultados/estrategias/results_estrategias.csv).

|Estratégia|Com solução (84): pistas originais|Sem solução (6): regras satisfeitas|Pistas soltas sem necessidade|Tempo médio (s), com solução|
|---|---|---|---|---|
|LTN (configuração original)|68|0|–|7,55|
|LTN com existencial por média-p|80|0|–|4,69|
|LTN com reinícios|81|0|–|4,10|
|LTN com média-p e reinícios|84|0|–|4,25|
|LBM|84|0|–|2,14|
|LTN + degree|73|5|17|9,06|
|LTN com reinícios + degree|81|5|1|4,38|
|LBM + degree|84|6|0|2,37|
|Só propagação unitária|81|0|–|0,003|
|Híbrido com LTN|84|6|0|0,05|
|Híbrido com LBM|84|6|0|0,05|

**Reinícios no LTN.** Uma tentativa de 2000 épocas foi trocada por até quatro de 500, com o mesmo limite total. O LTN costuma convergir em poucas centenas de épocas ou ficar preso, de modo que recomeçar vale mais do que insistir.

**Operador existencial.** O LTN do projeto usa a soma probabilística, 1 − ∏(1 − x), e não a média-p do LTNtorch. Com a média (p = 2), até a solução correta recebe satisfação 0,50, contra 0,999 com a soma. Mesmo assim, a média resolveu mais tabuleiros. Nossa interpretação é que isso ocorre porque o treino para assim que o argmax forma um tabuleiro válido, sem exigir satisfação alta. O valor fuzzy, portanto, não deve ser lido como probabilidade de acerto.

**Propagação unitária.** É a regra do DPLL: quando só resta um literal possível numa cláusula, ele é fixado. Ela resolveu sozinha os 27 tabuleiros de solução única e acusou conflito nos dois sem solução. Isso mostra que os tabuleiros 4×4 do benchmark, inclusive os difíceis, não exigem busca quando têm solução única.

**MaxSAT exato.** O RC2, do PySAT, calcula o menor número de pistas a soltar: 1 em cada um dos dois tabuleiros sem solução.

**Híbrido.** Propaga, chama o LTN (com reinícios) ou o LBM apenas se sobrar célula vazia e só relaxa pistas quando o RC2 indica que não há solução. Assim, resolve a limitação do reparo apontada na pergunta 11. No 4×4, porém, ele chamou o LTN ou o LBM em apenas 9 das 90 execuções; as demais foram decididas só pela propagação. O papel do solver aparece melhor nos tabuleiros 9×9 com menos pistas (seção 6.2).

**Reparo em mais tabuleiros sem solução.** O benchmark principal tem só dois tabuleiros sem solução, pouco para comparar heurísticas. Acrescentamos oito, cada um com quatro pistas e nenhuma repetição visível em linha, coluna ou bloco. Em todos, o RC2 confirma que basta soltar uma pista. São 24 execuções por linha (8 tabuleiros × 3 seeds).

|Solver|Estratégia|Regras satisfeitas (de 24)|Com o mínimo de 1 pista|Pistas soltas, média|Tempo médio (s)|
|---|---|---|---|---|---|
|LTN|degree|16|15|1,04|49,95|
|LTN|random|16|15|1,12|55,19|
|LTN|greedy|16|15|1,04|51,18|
|LTN|híbrido|22|22|1,00|4,21|
|LTN com reinícios|degree|20|19|1,04|49,69|
|LTN com reinícios|random|20|19|1,17|54,55|
|LTN com reinícios|greedy|20|19|1,04|51,79|
|LTN com reinícios|híbrido|24|24|1,00|2,71|
|LBM|degree|24|23|1,04|15,38|
|LBM|random|24|24|1,00|13,29|
|LBM|greedy|24|23|1,04|14,37|
|LBM|híbrido|24|24|1,00|0,97|

O resultado depende mais do solver do que da heurística: trocar degree por greedy ou random não mudou nenhum total de acertos, e trocar o LTN pelo LBM mudou de 16 para 24. O laço gasta uma busca inteira para descobrir que o tabuleiro não tem solução, e o híbrido evita esse custo porque o RC2 responde antes. Tabuleiros em [benchmark_4x4_sem_solucao.csv](../data/benchmark_4x4_sem_solucao.csv) e execuções em [results_estrategias_reparo.csv](../resultados/estrategias/results_estrategias_reparo.csv).

**O que acontece antes da extração.** O argmax escolhe um número por célula e, com isso, esconde as violações de R1. Para ver o erro de cada método, contamos as cláusulas violadas no estado anterior à extração (no LTN, um literal conta como verdadeiro quando seu grau passa de 0,5):

|Método|Falhas|R1|R2|R3|R4|Células sem valor|Células com mais de um valor|
|---|---|---|---|---|---|---|---|
|LTN|22|85|23|23|23|54|31|
|LBM|6|6|6|12|6|–|–|

No LTN, mais da metade das violações está em R1. O treino estaciona com células em que nenhum número passa de 0,5 e outras em que dois passam, e linhas, colunas e blocos quase se cumprem com essa atribuição incompleta. Quando o argmax obriga cada célula a ter um número, o erro reaparece como repetição em R2, R3 e R4, que é o que a pergunta 5 registra. No LBM, os seis casos são os tabuleiros sem solução: a energia para no menor conflito que a busca encontrou, e não há estado com energia zero.

## 5. Três históricos completos de reparo

Os resumos abaixo registram todas as chamadas de reparo e seus tabuleiros. Os arquivos vinculados guardam cada ponto de satisfação ou energia, inclusive as tentativas do LBM. Os casos 1 e 2 vêm da rodada da amostra de seis tabuleiros e o caso 3 vem do benchmark ampliado. Isso permite reproduzir três trajetórias distintas sem combinar seus tempos na mesma estatística. As coordenadas dos resets começam em 1.

**Caso 1. LBM + MaxSAT com degree, tabuleiro 2, seed 0.**

Entrada: `0 0 0 1 / 3 0 0 0 / 0 2 0 0 / 0 0 3 0`. Saída: `4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2`. Reparos: 1. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|6|(2,1)|60000 passos. energia inicial → final por tentativa: 430 → 60, 360 → 80, 450 → 60|4 3 2 1 / 3 1 4 3 / 3 2 1 4 / 1 4 3 2|
|1|0|nenhum|7624 passos. energia inicial → final por tentativa: 420 → 0|4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2|

[Traços integrais e pistas ativas](../resultados/4x4/results.sample.repair_traces.json).

**Caso 2. LTN + MaxSAT com greedy, tabuleiro 1, seed 0.**

Entrada: `0 0 3 4 / 0 0 1 0 / 2 0 0 0 / 0 3 0 0`. Saída: `1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1`. Reparos: 2. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|18|(1,3)|2000 épocas. satisfação 0,68 → 0,78|1 2 3 4 / 3 2 1 2 / 2 1 3 3 / 1 3 2 1|
|1|12|(3,1)|2000 épocas. satisfação 0,69 → 0,77|2 1 3 4 / 4 3 1 2 / 2 4 2 1 / 1 3 4 4|
|2|0|nenhum|96 épocas. satisfação 0,69 → 0,73|1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1|

[Traços integrais e pistas ativas](../resultados/4x4/results.sample.repair_traces.json).

**Caso 3. LTN + MaxSAT com random, tabuleiro 28, seed 1.**

Entrada: `0 0 0 0 / 1 4 0 0 / 0 0 4 3 / 0 0 0 0`. Saída: `2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1`. Reparos: 1. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|6|(2,1)|2000 épocas. satisfação 0,69 → 0,80|2 3 1 4 / 1 4 3 2 / 1 2 4 3 / 3 1 2 1|
|1|0|nenhum|136 épocas. satisfação 0,70 → 0,75|2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1|

[Traços integrais e pistas ativas](../resultados/4x4/results.repair_traces.json).

## 6. Bônus 9×9

### 6.1 Benchmark original

A adaptação usa blocos 3×3, 729 variáveis e 11.988 cláusulas antes das pistas. Foram avaliados nove tabuleiros, três por nível, com seed 0 e corte de 60 segundos para cada configuração. Os totais incluem as três heurísticas nos métodos com MaxSAT. Em 72 execuções, 16 resolveram com as pistas originais, duas devolveram resultados inválidos e 54 atingiram o limite. O alto número de interrupções limita a comparação entre heurísticas e deriva tanto do orçamento quanto da carga de execução. Trata-se de um protocolo distinto do 4×4, com uma única seed.

|Método|N|Originais|Inválidas|Limite de tempo|
|---|---|---|---|---|
|LTN|9|3|0|6|
|LBM|9|1|2|6|
|LTN + MaxSAT|27|9|0|18|
|LBM + MaxSAT|27|3|0|24|

Em uma demonstração controlada, a célula (1,1) recebeu um valor que duplicava uma pista da primeira linha. Com degree, LTN e LBM identificaram seis violações iniciais e obtiveram zero violações na KB ativa após um reparo nessa coordenada. Em ambos, a KB original manteve uma violação. Essa demonstração verifica o ciclo de reparo 9×9 e foi registrada separadamente para preservar a interpretação do benchmark. Ver [results_9x9.csv](../resultados/9x9/results_9x9.csv) e [bonus_9x9_demo.json](../resultados/9x9/bonus_9x9_demo.json).

### 6.2 LBM por célula e híbrido

Experimento posterior, nos mesmos nove tabuleiros, com as seeds 0, 1 e 2, outra máquina e sem corte de tempo. Os métodos originais foram repetidos para a comparação ser justa. Cada nível tem nove execuções; a tabela conta as que respeitam todas as pistas originais.

|Método|Fácil|Médio|Difícil|Tempo médio (s): fácil / médio / difícil|
|---|---|---|---|---|
|LTN original|6|2|0|21,7 / 41,2 / 46,0|
|LTN com média-p e reinícios|0|0|0|45,6 / 44,6 / 47,7|
|LBM original|5|0|0|20,2 / 28,2 / 26,7|
|LBM por célula|9|9|7|0,02 / 0,65 / 7,45|
|Propagação unitária|9|9|9|0,04 / 0,04 / 0,04|
|Híbrido|9|9|9|0,10 / 0,08 / 0,07|

**LBM por célula.** A energia e a regra de Metropolis são as mesmas. O que muda é a proposta: em vez de inverter um ou dois bits, troca-se o número de uma célula inteira. No LBM original, muitas trocas de número passam por um estado com a célula vazia ou com dois números, que custa energia. Com a troca direta, R1 vale sempre. Também mudaram as temperaturas (de 10 a 2,5, no lugar de 50 a 0,5) e o orçamento (até dez tentativas de dois milhões de passos, no lugar de três de 100 mil). As temperaturas foram ajustadas nos mesmos tabuleiros, sobretudo com outras seeds.

**De onde vem o ganho.** Para separar os efeitos, partimos do LBM original e mudamos um fator de cada vez, com três seeds. A tabela conta as execuções resolvidas, nos nove tabuleiros do benchmark e nos dez com menos pistas descritos adiante.

|Proposta|Temperaturas|Passos|Benchmark (27)|36 pistas (15)|26 pistas (15)|
|---|---|---|---|---|---|
|Bits (LBM original)|50 a 0,5|3 × 100 mil|5|1|0|
|Bits|10 a 2,5|3 × 100 mil|8|1|0|
|Célula|50 a 0,5|3 × 100 mil|8|3|0|
|Célula|10 a 2,5|3 × 100 mil|15|6|0|
|Célula|50 a 0,5|10 × 2 milhões|26|15|6|
|Célula (LBM por célula)|10 a 2,5|10 × 2 milhões|25|15|9|

Nenhuma mudança isolada explica o ganho. A troca por célula com mais passos é a combinação que mais pesa. Com 100 mil passos, as novas temperaturas ajudam; com dois milhões, a diferença é pequena. A troca por célula também é mais barata: com o mesmo limite de passos, cada execução levou cerca de 0,3 s, contra 23 a 31 s da proposta por bits, em parte porque a variação de energia sai de contadores, e não das cláusulas. Não testamos a proposta por bits com dois milhões de passos, pelo custo. Código em [ablacao.py](../sudoku_9x9/ablacao.py) e dados em [results_9x9_ablacao.csv](../resultados/estrategias/results_9x9_ablacao.csv).

**O que não funcionou.** A média-p com reinícios, a melhor configuração do LTN no 4×4, não resolveu nenhum tabuleiro 9×9. O resultado do 4×4 não se transfere.

**Propagação.** Resolveu sozinha os nove tabuleiros. Mesmo os difíceis, com 30 pistas, saem por dedução direta, sem busca. Neles, portanto, não dá para saber se o híbrido precisa do solver. O conjunto com menos pistas, a seguir, responde a isso.

**Tabuleiros sem solução.** Trocamos uma pista de cada tabuleiro por outra que o torna insolúvel sem repetir número à vista. O RC2 confirma que basta soltar uma pista em cada um. Nas 27 execuções, o híbrido soltou sempre 1 pista, em 0,24 s em média. O LBM por célula com degree também terminou todas, mas soltou 1,56 pista em média e levou 26,7 s.

**Tabuleiros com menos pistas.** Para exigir busca, usamos outros dez tabuleiros de solução única, cinco com 36 pistas e cinco com 26, obtidos retirando pistas de grades completas enquanto a solução continuasse única. As grades foram sorteadas à parte e nenhuma coincide com as do benchmark ([tabuleiros.py](../sudoku_9x9/tabuleiros.py)). São 15 execuções por coluna.

|Método|36 pistas|26 pistas|Tempo médio (s): 36 / 26 pistas|
|---|---|---|---|
|LTN original|12|0|23,2 / 43,5|
|LTN com média-p e reinícios|0|0|45,7 / 45,4|
|LBM original|1|0|26,2 / 27,0|
|LBM por célula|15|9|0,30 / 9,1|
|Propagação unitária|15|12|0,02 / 0,03|
|Híbrido|15|15|0,10 / 0,42|

Com 26 pistas, nenhuma das partes resolve tudo: a propagação para em um dos cinco tabuleiros, e o LBM por célula falha em seis das 15 execuções. Juntas, resolvem as 15. A propagação fixa as células dedutíveis, e o LBM procura só nas que sobram. O conjunto traz ainda cinco tabuleiros sem solução, com 30 pistas: o híbrido soltou sempre 1 pista (0,32 s), e o LBM por célula com degree soltou 1,47 em média (27,7 s). Tabuleiros em [benchmark_9x9_busca.csv](../data/benchmark_9x9_busca.csv).

O LTN original resolveu 12 de 15 com 36 pistas, mas só 2 de 9 nos tabuleiros médios do benchmark, que têm o mesmo número de pistas. O resultado depende muito do tabuleiro, e cinco por grupo é uma amostra pequena. Com 30 pistas ou menos, ele não resolveu nenhum.

Código em [sudoku_9x9/estrategias.py](../sudoku_9x9/estrategias.py) e dados em [results_9x9_estrategias.csv](../resultados/estrategias/results_9x9_estrategias.csv).

## Referências

- Mota, E. Trabalho 3 de Fundamentos de IA. [Enunciado](../ENUNCIADO.pdf) e [notas de teoria](teoria.md), ICOMP/UFAM, 2026.
- Badreddine, S., d’Avila Garcez, A., Serafini, L. e Spranger, M. Logic Tensor Networks. Artificial Intelligence, 303, 103649, 2022.
- Carraro, T., Serafini, L. e Aiolli, F. LTNtorch: PyTorch Implementation of Logic Tensor Networks. arXiv:2409.16045, 2024.
- Tran, S., Mota, E. e d’Avila Garcez, A. Reasoning in Neurosymbolic AI. arXiv:2505.20313, 2025.
- Cai, S. e Lei, Z. Old techniques in new ways: Clause weighting, unit propagation and hybridization for maximum satisfiability. Artificial Intelligence, 287, 103354, 2020.
- Ignatiev, A., Morgado, A. e Marques-Silva, J. RC2: an efficient MaxSAT solver. Journal on Satisfiability, Boolean Modeling and Computation, 11(1), 53–64, 2019.
- Kirkpatrick, S., Gelatt, C. D. e Vecchi, M. P. Optimization by Simulated Annealing. Science, 220(4598), 671–680, 1983.
- OpenAI. ChatGPT/Codex. Apoio na consolidação das métricas, redação e revisão.
- Anthropic. Claude. Apoio na revisão do texto e do relatório.
