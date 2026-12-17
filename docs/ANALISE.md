# Raciocínio neuro-simbólico aplicado ao Sudoku

- **Equipe e divisão das seções:** a confirmar.
- **Disciplina:** Fundamentos de IA, ICOMP/UFAM.
- **Repositório:** [Trabalho3-sudoku](https://github.com/Cirting/Trabalho3-sudoku).

## 1. Contexto e abordagens

Uma casa do Sudoku está ligada → sua linha, → sua coluna e ao seu bloco. Preencher um número muda as possibilidades de várias outras casas, inclusive de casas que ainda estão vazias. Por isso, a tarefa permite observar como diferentes modelos incorporam as mesmas restrições e como lidam com estados que satisfazem apenas parte delas. A base de conhecimento (KB) usa um literal por combinação de linha, coluna e número. A presença de pelo menos um número e as exclusões por pares impõem exatamente um valor para cada grupo de R1–R4. As pistas formam cláusulas unitárias, identificadas como R5. O 4×4 possui 64 variáveis e 448 cláusulas antes de adicionar pistas.

O LTN representa valores de verdade contínuos com sigmoides. A satisfação das quatro regras estruturais → agregada na função de perda, que acrescenta uma penalidade para pistas incompatíveis com o estado contínuo. O Adam ajusta o tensor de parâmetros. A extração toma o maior valor em cada casa e preserva as pistas fixas. Uma satisfação fuzzy alta → informativa durante o treinamento, mas a aprovação do tabuleiro extraído depende da verificação discreta das cláusulas. Isso torna possível acompanhar tanto a qualidade do estado contínuo quanto o resultado que o usuário efetivamente recebe.

O LBM atribui energia a configurações binárias. Cada cláusula contribui com o produto dos complementos dos valores dos seus literais, e sua energia → a soma ponderada dessas contribuições. O simulated annealing propõe mudanças locais e aceita algumas subidas de energia conforme a temperatura. O modelo → generativo porque pode partir de uma configuração aleatória e amostrar candidatos favorecidos pela energia lógica, inclusive sem receber um tabuleiro resolvido. O laço inspirado em MaxSAT observa a resposta dos solvers, identifica cláusulas violadas, relaxa uma pista selecionada e chama o mesmo solver novamente. Nesse ciclo, a KB estrutural permanece obrigatória. Degree usa a frequência da casa nas violações, random escolhe entre as candidatas com seed fixa e greedy avalia o efeito de testar cada reset.

## 2. Protocolo e resultados 4×4

O benchmark reúne dez tabuleiros por dificuldade. Seis vieram da amostra original e 24 foram gerados com solução única. Entre os originais, os índices 2 e 4 são inconsistentes e o índice 5 admite duas soluções. Os índices começam em zero. Para cada tabuleiro foram usadas as sementes 0, 1 e 2 em oito configurações: dois métodos isolados e seis combinações dos dois solvers com as três heurísticas de reparo. Isso totaliza 720 execuções, das quais 620 satisfizeram todas as pistas originais, 55 resolveram apenas a KB relaxada, 40 terminaram com violações e cinco atingiram o timeout de 120 segundos.

Cada taxa usa o total de tentativas do grupo. A média de tempo inclui o corte por timeout, enquanto médias de violações, reparos e iterações usam as métricas disponíveis. A variância → amostral. Uma época de Adam e um passo de Metropolis têm custos diferentes, por isso as iterações são registradas com a unidade correspondente. O benchmark foi retomado de um checkpoint. A carga de CPU variou entre lotes, inclusive por concorrência com a suíte de testes e o bônus, de modo que os tempos são descritivos e dependem do ambiente. O aquecimento inicial dos trabalhadores fica fora da duração do solver.

|Nível|Método|N|Orig. %|Total %|Tempo (s)|Var. (só)|Viol.|
|---|---|---|---|---|---|---|---|
|easy|LTN|30|93,33|93,33|2,50|52,85|1,00|
|easy|LBM|30|100,00|100,00|1,15|0,06|0,00|
|easy|LTN + MaxSAT|90|96,67|100,00|2,91|82,15|0,00|
|easy|LBM + MaxSAT|90|100,00|100,00|1,15|0,08|0,00|
|medium|LTN|30|66,67|66,67|12,87|360,11|2,93|
|medium|LBM|30|90,00|90,00|2,69|8,10|0,67|
|medium|LTN + MaxSAT|90|76,67|92,22|20,49|959,90|0,34|
|medium|LBM + MaxSAT|90|90,00|100,00|2,76|9,94|0,00|
|hard|LTN|30|66,67|66,67|19,56|881,42|2,60|
|hard|LBM|30|90,00|90,00|6,81|19,14|0,67|
|hard|LTN + MaxSAT|90|66,67|88,89|22,99|1220,19|0,48|
|hard|LBM + MaxSAT|90|90,00|100,00|7,44|29,67|0,00|

Orig. → a taxa que satisfaz a KB original. Total inclui a KB relaxada. Viol. → a média de violações residuais na KB ativa. As células ficam preenchidas na saída final dos dois solvers, e a avaliação compara o tabuleiro extraído com a KB. Uma saída com zero violações ativas pode ainda contrariar pistas do problema original. Além da tabela, os registros por execução conservam a seed, o tabuleiro, as pistas alteradas e a contagem de violações originais. Os arquivos [results.csv](../results.csv) e [results.summary.csv](../results.summary.csv) incluem a quantidade de épocas ou passos e as demais médias e variâncias.

|Método|Heurística|Orig.|Relax.|Falha|Timeout|Reparos médios|
|---|---|---|---|---|---|---|
|LTN + MaxSAT|degree|73|13|3|1|0,27|
|LTN + MaxSAT|random|70|12|5|3|0,26|
|LTN + MaxSAT|greedy|73|12|4|1|0,27|
|LBM + MaxSAT|degree|84|6|0|0|0,07|
|LBM + MaxSAT|random|84|6|0|0|0,10|
|LBM + MaxSAT|greedy|84|6|0|0|0,07|

No LTN, degree obteve 86 sucessos em 90, greedy obteve 85 e random obteve 82. A diferença entre degree e greedy equivale a uma tentativa nesta amostra e não estabelece superioridade geral. As três heurísticas do LBM chegaram a 90 sucessos com a KB ativa e a 84 com a KB original. No LBM, a escolha da heurística pode mudar quais pistas são removidas e quantas chamadas são necessárias, mesmo quando a taxa final → igual. A comparação detalhada por dificuldade está em [results.summary_heuristics.csv](../results.summary_heuristics.csv).

## 3. Comparação par a par e discussão

|Nível|Ambos válidos|Iguais válidos|Só LTN|Só LBM|Ambos falham|
|---|---|---|---|---|---|
|easy|28|28|0|2|0|
|medium|20|20|0|7|3|
|hard|20|19|0|7|3|

Cada linha resume 30 pares, com mesmo tabuleiro e seed. Dos 68 pares em que ambos os solvers isolados resolveram, 67 produziram soluções idênticas. A célula a célula está registrada em [results.pairwise.csv](../results.pairwise.csv), que inclui a coluna cells_diff para cada par com duas saídas. Um tabuleiro coincidente pode ser inválido para ambos, como ocorreu uma vez em medium. Por isso, a identidade da saída foi separada da identidade entre soluções válidas. A existência de uma instância com duas soluções também permite que duas respostas diferentes satisfaçam as mesmas pistas.

A média do LBM isolado foi menor nos três níveis, com 1,15 s, 2,69 s e 6,81 s, ante 2,50 s, 12,87 s e 19,56 s do LTN. A contagem da primeira convergência dá outra perspectiva. O LTN terminou primeiro em 26 pares easy, 17 medium e 18 hard. O LBM terminou primeiro em 4, 10 e 9 pares, respectivamente, considerando também os casos em que só ele resolveu. As duas leituras são compatíveis com uma distribuição assimétrica. O LTN foi rápido em muitos casos que resolveu, mas as tentativas longas elevaram sua média. No protocolo, diferenças curtas de tempo podem depender da carga da máquina, portanto o resultado temporal deve ser interpretado junto da concordância de resolução.

A estabilidade foi calculada agrupando as três seeds por tabuleiro, método e heurística. Entre os métodos isolados, cada solver apresentou mais de uma solução válida em um dos 30 tabuleiros. Entre os reparadores, 22 grupos tabuleiro–heurística do LTN e nove do LBM apresentaram múltiplas soluções válidas para suas respectivas KBs ativas. Essas contagens incluem soluções após relaxamento e devem ser lidas ao lado da preservação das pistas. A variação entre seeds também aparece nas durações, violações e iterações por tabuleiro, no arquivo [results.stability.csv](../results.stability.csv). Um método pode devolver sempre o mesmo tabuleiro quando converge e ainda apresentar falhas em outras seeds.

Nos métodos isolados, a coluna (R3) acumulou o maior número de violações. Para o LTN, as contagens totais em R2, R3 e R4 foram 64, 70 e 62. No LBM foram 12, 16 e 12. A extração discreta preenche cada casa com um valor e preserva as pistas fixas, o que explica a ausência de violações R1 e R5 nesses resultados isolados. Os erros remanescentes concentram-se na coordenação dos valores entre casas. Nos casos resolvidos após reparo, violações de R5 da KB original medem o custo de alterar pistas e devem ser distinguidas de falhas de linha, coluna ou bloco.

O LTN teve vantagem de tempo em numerosos pares com duas soluções válidas. O LBM apresentou maior taxa de resolução original (84 de 90 contra 68 de 90) e resolveu sete casos medium e sete hard em que o LTN falhou. Os seis casos em que ambos falharam correspondem às duas entradas inconsistentes sob as três seeds. Nelas, nenhuma atribuição consegue preservar todas as pistas. O ganho bruto do MaxSAT foi maior no LTN quando se aceita a KB relaxada: 75,56% para 93,70%, contra 93,33% para 100% no LBM. Se o critério exigir todas as pistas originais, o ganho cai para 4,44 pontos percentuais no LTN e zero no LBM.

A otimização fuzzy pode estabilizar em regiões em que os graus de verdade não produzem uma atribuição discreta válida. O annealing também pode ficar em configurações de energia positiva se o orçamento expirar ou se a temperatura baixar antes de encontrar movimentos úteis. No reparo, uma pista ligada a muitas cláusulas violadas pode estar correta. Relax.-la abre novas possibilidades, mas → uma intervenção que deve permanecer visível no histórico. A amostra pequena por dificuldade e o conjunto reduzido de seeds limitam a generalização desses resultados. A geração dos tabuleiros adicionais usa um verificador de unicidade fora das medições, e as soluções reportadas são produzidas pelos métodos avaliados.

Em um teste adicional fora do benchmark, o LBM recebeu um tabuleiro vazio e gerou três soluções distintas nas seeds 0, 1 e 2. As soluções tiveram energia zero e nenhuma violação, consumindo respectivamente 9.514, 10.902 e 30.392 passos. Como não havia pistas, o experimento mostra a geração orientada pela KB estrutural. A diferença de custo entre as três tentativas também ilustra a variabilidade inerente ao processo de amostragem.

## 4. Três históricos completos de reparo

Os resumos abaixo registram todas as chamadas de reparo e seus tabuleiros. Os arquivos vinculados guardam cada ponto de satisfação ou energia, inclusive as tentativas do LBM. Os casos 1 e 2 vêm da rodada da amostra de seis tabuleiros e o caso 3 vem do benchmark ampliado. Isso permite reproduzir três trajetórias distintas sem combinar seus tempos na mesma estatística. As coordenadas dos resets começam em 1.

**Caso 1. LBM + MaxSAT com degree, tabuleiro 2, seed 0.**

Entrada: `0 0 0 1 / 3 0 0 0 / 0 2 0 0 / 0 0 3 0`. Saída: `4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2`. Reparos: 1. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|6|(2,1)|60000 passos. energia inicial → final por tentativa: 430 → 60, 360 → 80, 450 → 60|4 3 2 1 / 3 1 4 3 / 3 2 1 4 / 1 4 3 2|
|1|0|nenhum|7624 passos. energia inicial → final por tentativa: 420 → 0|4 3 2 1 / 2 1 4 3 / 3 2 1 4 / 1 4 3 2|

[Traços integrais e pistas ativas](../results.sample.repair_traces.json).

**Caso 2. LTN + MaxSAT com greedy, tabuleiro 1, seed 0.**

Entrada: `0 0 3 4 / 0 0 1 0 / 2 0 0 0 / 0 3 0 0`. Saída: `1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1`. Reparos: 2. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|18|(1,3)|2000 épocas. satisfação 0,68 → 0,78|1 2 3 4 / 3 2 1 2 / 2 1 3 3 / 1 3 2 1|
|1|12|(3,1)|2000 épocas. satisfação 0,69 → 0,77|2 1 3 4 / 4 3 1 2 / 2 4 2 1 / 1 3 4 4|
|2|0|nenhum|96 épocas. satisfação 0,69 → 0,73|1 2 3 4 / 3 4 1 2 / 4 1 2 3 / 2 3 4 1|

[Traços integrais e pistas ativas](../results.sample.repair_traces.json).

**Caso 3. LTN + MaxSAT com random, tabuleiro 28, seed 1.**

Entrada: `0 0 0 0 / 1 4 0 0 / 0 0 4 3 / 0 0 0 0`. Saída: `2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1`. Reparos: 1. Violações finais: 0 na KB ativa e 1 na original.

|Iter.|Viol.|Reset|Traço resumido|Tabuleiro proposto|
|---|---|---|---|---|
|0|6|(2,1)|2000 épocas. satisfação 0,69 → 0,80|2 3 1 4 / 1 4 3 2 / 1 2 4 3 / 3 1 2 1|
|1|0|nenhum|136 épocas. satisfação 0,70 → 0,75|2 1 3 4 / 3 4 1 2 / 1 2 4 3 / 4 3 2 1|

[Traços integrais e pistas ativas](../results.repair_traces.json).

## 5. Bônus 9×9

A adaptação usa blocos 3×3, 729 variáveis e 11.988 cláusulas antes das pistas. Foram avaliados nove tabuleiros, três por nível, com seed 0 e corte de 60 segundos para cada configuração. Os totais incluem as três heurísticas nos métodos com MaxSAT. Em 72 execuções, 16 resolveram com as pistas originais, duas devolveram resultados inválidos e 54 atingiram o limite. O alto número de interrupções limita a comparação entre heurísticas e deriva tanto do orçamento quanto da carga de execução. Trata-se de um protocolo distinto do 4×4, com uma única seed.

|Método|N|Originais|Inválidas|Timeout|
|---|---|---|---|---|
|LTN|9|3|0|6|
|LBM|9|1|2|6|
|LTN + MaxSAT|27|9|0|18|
|LBM + MaxSAT|27|3|0|24|

Em uma demonstração controlada, a célula (1,1) recebeu um valor que duplicava uma pista da primeira linha. Com degree, LTN e LBM identificaram seis violações iniciais e obtiveram zero violações na KB ativa após um reparo nessa coordenada. Em ambos, a KB original manteve uma violação. Essa demonstração verifica o ciclo de reparo 9×9 e foi registrada separadamente para preservar a interpretação do benchmark. Ver [results_9x9.csv](../results_9x9.csv) e [bonus_9x9_demo.json](../bonus_9x9_demo.json).

## Referências

- Mota, E. Trabalho 3 de Fundamentos de IA. [Enunciado](../ENUNCIADO.pdf) e [notas de teoria](teoria.md), ICOMP/UFAM, 2026.
- Badreddine, S., d’Avila Garcez, A., Serafini, L. e Spranger, M. Logic Tensor Networks. Artificial Intelligence, 303, 103649, 2022.
- Kirkpatrick, S., Gelatt, C. D. e Vecchi, M. P. Optimization by Simulated Annealing. Science, 220(4598), 671–680, 1983.
- OpenAI. ChatGPT/Codex. Apoio na consolidação das métricas, redação e revisão.
