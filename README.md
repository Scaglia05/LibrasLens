# LibrasLens: reconhecimento de sinais estáticos de Libras

O LibrasLens captura a mão pela webcam, reconhece sinais estáticos da Língua Brasileira de Sinais (Libras) e monta um texto, que pode ser convertido em voz. O reconhecimento dos sinais estáticos usa uma rede Multilayer Perceptron (MLP) sobre os pontos da mão detectados pelo MediaPipe Hands, um quadro por vez. As letras J e Z, que dependem de um traço no tempo, têm um reconhecedor próprio, descrito em "Letras com movimento (J e Z)"; esse reconhecedor foi implementado e testado com dados sintéticos, mas ainda não foi medido com câmera nem com pessoas.

## Equipe e orientação

* **Integrante:** Guilherme Augusto Scaglia.
* **Instituição:** Engenharia da Computação, Fundação Hermínio Ometto (FHO).
* **Orientador:** Prof. Renato Cagnin.

## Funcionamento

1. **Extração:** o MediaPipe Hands localiza 21 pontos de uma mão, o que gera 63 valores (x, y, z).
2. **Normalização:** os pontos são centrados no pulso e divididos pela distância entre o pulso e a base do dedo médio. Isso reduz o efeito da posição na tela e da distância até a câmera.
3. **Classificação:** uma MLP com camadas de 128, 64 e 32 neurônios, com `BatchNormalization` e `Dropout`, atribui o sinal.
4. **Texto e voz:** o sinal é confirmado quando se repete com confiança acima de 98%. Após 7 segundos sem mão na imagem, o texto é lido pelo `gTTS`.
5. **Letras com movimento:** a velocidade da mão decide, sem tecla de ativação, entre o MLP (mão parada) e o reconhecedor de traço (mão em movimento). Ver "Letras com movimento (J e Z)".

## Vocabulário

A base fixa (alfabeto e comandos) está em `src/vocabulario.json` e não pode ser redefinida nem removida por comando. Sinais do grupo ficam em `data/sinais_personalizados.json`, criado e editado por `src/sinais.py` (ver "Sinais personalizados").

| Rótulo | Efeito no texto | Situação |
| --- | --- | --- |
| `A` a `Z` | acrescenta a letra | presente na base inicial; `J` e `Z` são de movimento (reconhecidas pelo traço, não pelo MLP) |
| `ESPACO` | acrescenta um espaço | presente na base inicial |
| `APAGAR` | remove o último item (letra, espaço ou frase inteira) | presente na base inicial |
| `NENHUM` | nenhum: mão em repouso; zera a confirmação em andamento | exige coleta e novo treino (ver "Classe NENHUM") |
| `EU_TE_AMO` | acrescenta "Eu te amo" | exige coleta e novo treino |
| `OLA`, `TUDO_BEM` | nenhum | marcados como sinais com movimento; não são gravados nem reconhecidos |

Uma letra mantida diante da câmera se repete. Uma frase entra uma única vez e só se repete depois que a pose é desfeita.

A classificação de cada sinal como estático ou com movimento é uma suposição do projeto e não foi validada por intérprete nem por referência de Libras. A forma do traço de `J` e de `Z` e a relação de `J` com `I` também não foram confirmadas com intérprete.

## Instalação

Requisitos: Windows (o coletor usa o módulo `winsound`), Python 3.11 e webcam.

Na raiz do projeto, em PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Os comandos seguintes supõem o ambiente `.venv` ativado. Se o PowerShell bloquear a ativação, use `.\.venv\Scripts\python.exe` no lugar de `python` e `.\.venv\Scripts\python.exe -m streamlit` no lugar de `streamlit`.

## Execução

O repositório já contém a base inicial (`data/pontos/dados_libras.csv`), mas não contém modelo treinado. Para usar o aplicativo, execute os passos 2, 3 e 4; o passo 1 é necessário apenas para acrescentar dados.

### Menu de gravação

Grava, regrava e treina o alfabeto sem digitar comandos:

```powershell
python src/menu.py
```

A janela tem um quadrado para cada item: as 24 letras paradas, `ESPACO`, `APAGAR`, `NENHUM`, `J`, `Z` e `NENHUM` (movimento). Quadrado vivo indica item pendente; quadrado apagado, item gravado pelo sinalizador informado no alto (padrão `P01`; após digitar outro, pressione Enter). Um clique, após confirmação, abre a câmera para gravar somente aquele item; ao fechá-la, o menu volta. Se a câmera travar, "Parar" encerra o coletor sem fechar o menu.

* Uma pose conta como gravada com 200 amostras seguidas ou mais (o coletor pede 500).
* Nos sinais de movimento, contam somente as repetições utilizáveis, isto é, aquelas das quais o preparo do treino extrai um traço. `J` e `Z` pedem 30; `NENHUM` (movimento) pede 60 no total, somando os subtipos, escolhidos no alto da janela (padrão `solto`, até 30 por vez). A tela mostra o total e a contagem por subtipo, e cada gravação pede apenas o que falta. O subtipo `parada` (mão imóvel) não gera traço e, por isso, não soma ao total.
* Regravar não apaga arquivos. Uma pose só substitui a anterior com ao menos 200 amostras. Um sinal de movimento é gravado em `data/sequencias/provisorio/` e só substitui o anterior quando as novas repetições ficam completas; até lá, a anterior continua valendo. Em `NENHUM` (movimento), a regravação substitui somente o subtipo escolhido. As repetições substituídas vão para `data/sequencias/arquivo/`.
* "Regravar tudo" move as gravações do sinalizador para as subpastas `arquivo/` de `data/pontos/sessoes/` e de `data/sequencias/`. Se algum arquivo estiver aberto em outro programa, nada é movido.
* "Treinar" é liberado com todos os quadrados gravados e usa somente o sinalizador informado. Executa `preprocessar.py --sem-legado --so-mais-recente --sinalizador P01`, `treinar.py` e `treinar_sequencias.py --sinalizador P01`, e para no primeiro erro. A base inicial fica de fora; `EU_TE_AMO`, que não está no menu, só entra se for gravado pelo coletor.
* "Abrir aplicativo" executa o Streamlit. Enquanto ele estiver aberto, os demais botões ficam desabilitados; "Parar" o encerra.

### 1. Coleta (opcional)

```powershell
python src/coletar.py --sinalizador P01 --rotulos A,B --amostras 500
```

| Argumento | Descrição |
| --- | --- |
| `--sinalizador` | obrigatório; código de quem sinaliza, de `P01` a `P99` (não use nomes) |
| `--rotulos` | lista separada por vírgula; sem ele, todos os sinais estáticos |
| `--tipos` | filtra por tipo (`letra`, `comando`, `frase`), separado por vírgula; por exemplo, `--tipos letra` grava só as 26 letras |
| `--amostras` | amostras por rótulo; padrão 500 |

Teclas, com a janela do coletor em foco: `C` grava, `P` passa ao próximo rótulo e `ESC` encerra. Fechar a janela também encerra.

Cada execução cria um arquivo novo em `data/pontos/sessoes/`, gravado linha a linha. Nenhum arquivo anterior é sobrescrito. Essa pasta não é versionada, por conter dados de pessoas; faça cópia de segurança. A coleta com outras pessoas depende de consentimento e, para fins de pesquisa, de avaliação ética.

Grave ao menos 200 amostras seguidas de cada rótulo. Blocos menores vão somente para o treino, e o preparo é interrompido se algum rótulo ficar sem validação ou teste.

### Sinais personalizados

Para associar uma posição nova a uma palavra ou frase:

```powershell
python src/sinais.py adicionar OBRIGADO "Obrigado"
python src/sinais.py listar
python src/sinais.py conferir OBRIGADO
python src/sinais.py editar OBRIGADO --texto "Muito obrigado"
python src/sinais.py arquivar OBRIGADO
python src/sinais.py restaurar OBRIGADO
python src/sinais.py remover OBRIGADO
```

O rótulo usa maiúsculas, dígitos e `_`, começando por letra; não pode repetir um rótulo existente (as letras e os comandos são protegidos) e o texto falado não pode ser vazio (só os comandos da base, como `APAGAR` e `NENHUM`, são mudos). `--modo movimento` registra o sinal, mas o único modelo de sequências existente reconhece apenas `J` e `Z`; os demais sinais de movimento não são gravados nem reconhecidos. `listar` mostra os sinais de movimento como "aguardando modelo de sequências", e o aplicativo os lista na barra lateral. `remover` recusa o sinal que já tem dados gravados na base inicial ou em `data/pontos/sessoes/`, e informa o arquivo; apague ou mova esse arquivo antes.

Para corrigir ou desfazer sem perder dados:

* `editar ROTULO --texto "..."` troca o texto falado de um sinal personalizado; as gravações não mudam e o texto não pode ser vazio.
* `arquivar ROTULO` tira o sinal de uso sem apagar as gravações: ele sai do `--rotulos` padrão do coletor, do preparo (ignorado com aviso) e do texto do aplicativo. `restaurar ROTULO` desfaz, e o preparo volta a dar as mesmas contagens. `listar` mostra os arquivados à parte, e `adicionar` de um rótulo arquivado orienta a usar `restaurar`.
* Um rótulo que não está no vocabulário continua sendo erro no preparo; só o arquivado é ignorado.
* Um modelo treinado antes de arquivar ainda tem a classe: o aplicativo a ignora e avisa na barra lateral. Treine de novo para tirá-la.
* Depois de `arquivar` ou `restaurar`, rode `python src/preprocessar.py` de novo antes de `treinar.py`; sem isso o treino usa o preparo antigo. Arquivar um sinal já arquivado (ou restaurar um ativo) apenas avisa que nada mudou.
* Esses comandos recusam, com `Erro:`, um arquivo personalizado corrompido (item que não é objeto, sem `rotulo` ou com rótulo da base).
* O aplicativo relê o vocabulário a cada execução: `editar` vale sem reiniciar, e o texto já montado é mantido.
* As letras e os comandos da base (incluindo `NENHUM`) nunca são editados nem arquivados. Arquivos personalizados antigos, sem o campo `arquivado`, continuam válidos.

Fluxo completo:

1. `python src/sinais.py adicionar OBRIGADO "Obrigado"`
2. Grave o sinal junto de algumas letras, **na mesma sessão** (mesma câmera, luz e distância), por exemplo `python src/coletar.py --sinalizador P01 --rotulos OBRIGADO,A,B`. Para gravar só o alfabeto, use `--tipos letra`.
3. `python src/sinais.py conferir OBRIGADO`, antes de treinar (ver abaixo)
4. `python src/preprocessar.py`
5. `python src/treinar.py`
6. `streamlit run src/app.py`

Um modelo treinado antes do cadastro não conhece o rótulo novo; é preciso treinar de novo.

#### Conferir a confusão

`conferir ROTULO` usa os mesmos blocos de treino e validação do preparo. Ajusta um classificador de 1 vizinho mais próximo no treino e mede, na validação, quanto das amostras do rótulo cai em outra classe, informando a classe e a taxa (e, no sentido inverso, quais classes são previstas como o rótulo). Acima de 1% o comando avisa. É um teste barato e anterior ao treino da rede, e não o substitui. Se acusar confusão, regrave o sinal com uma pose mais distinta ou na mesma sessão da letra parecida.

Depois do treino, `metricas.json` traz `confusao`: a matriz do teste, o tamanho do teste por classe e os pares (real, previsto) acima de 1%, e o treino imprime um aviso por par. Com poucas amostras de teste por classe, uma taxa pequena pode ser acaso; confira `teste_por_classe`.

#### Classe NENHUM

A rede sempre escolhe uma classe, e com a mão em repouso uma frase poderia ser disparada. O vocabulário traz a classe `NENHUM` (comando sem texto) para isso. Grave-a com a mão relaxada em vários ângulos, a mão subindo e descendo, e as transições entre sinais, ao menos 200 amostras seguidas: `python src/coletar.py --sinalizador P01 --rotulos NENHUM,A,B`. Ela entra por padrão em `--rotulos`. O aplicativo não escreve nada ao vê-la e zera a confirmação em andamento, com qualquer confiança da rede (o mesmo vale para uma classe arquivada); já as demais classes só contam quando a confiança passa de 0,98. Se `NENHUM` não for gravada, ela não vira classe, e o modelo continua válido, mas sem proteção contra disparos com a mão em repouso. Uma `NENHUM` mal gravada (por exemplo, contendo uma pose de letra) reduz a acurácia das letras.

Limitações dos sinais personalizados:

* uma pose nova parecida com uma letra pode ser confundida com ela. `conferir` e a matriz de confusão tornam a confusão visível, mas só dentro dos dados gravados. Se o sinal for gravado em sessão separada das letras, o modelo pode separá-los pela câmera ou pela luz, e não pela forma da mão, e a confusão só aparece ao vivo; por isso a gravação conjunta;
* movimento de sinais personalizados não é reconhecido (só `J` e `Z` têm reconhecedor de traço); o MLP avalia um quadro por vez. `pontos.velocidade_pulso` mede o movimento do pulso numa sequência de quadros, mas não é usada pelo aplicativo (o segmentador de movimento usa a velocidade do conjunto dos pontos);
* com poucas amostras do sinal novo, o preparo recusa o rótulo (mínimo de 200 seguidas para validação e teste);
* a validação usa a mesma pessoa e a mesma sessão, portanto `conferir` pode dar falso alívio; só gravações de outras pessoas medem a confusão de verdade;
* nada disso foi testado com webcam nesta etapa.

### 2. Preparo

```powershell
python src/preprocessar.py
```

Junta a base inicial às sessões e gera `data_ready/`. Com `--sem-legado`, usa somente as sessões. Por padrão, todas as sessões somam. Com `--so-mais-recente`, usada pelo menu, de cada par (sinalizador, rótulo) vale apenas o bloco mais recente com ao menos 200 amostras, de modo que regravar um sinal substitui a gravação anterior; um bloco incompleto não substitui um completo. `--sinalizador P01` usa somente as sessões daquele código. A divisão em treino, validação e teste (70/15/15) é feita por blocos de tempo, para cada arquivo e rótulo, com 15 quadros descartados antes da validação e antes do teste. Somente com a base inicial, o resultado é de 9.800 amostras de treino, 1.680 de validação, 1.680 de teste e 840 descartadas.

### 3. Treino

```powershell
python src/treinar.py
```

Cria `models/AAAAMMDD-HHMMSS/` com `modelo.h5`, `classes.json` e `metricas.json`. Ao final, são exibidos os gráficos de acurácia e perda; feche a janela para encerrar o programa.

### 4. Aplicativo

```powershell
streamlit run src/app.py
```

O aplicativo abre o modelo completo mais recente de `models/`, sem edição de código. Ative o seletor "LIGAR SISTEMA". A voz exige acesso à internet; sem ele, o texto continua na tela.

### Letras com movimento (J e Z)

`J` e `Z` são definidas por um traço, e não por uma pose; por isso o vocabulário as marca como `movimento` e o MLP estático as ignora (um modelo antigo que ainda tenha essas classes é avisado na barra lateral). O reconhecedor delas é separado e, por ora, só existe com gravações próprias: o repositório não traz dados nem modelo dinâmico.

#### Fluxo

```powershell
python src/coletar_sequencias.py --sinalizador P01 --rotulos J,Z --reps 30
python src/coletar_sequencias.py --sinalizador P01 --rotulos NENHUM --subtipo solto --reps 30
python src/analisar_sequencias.py pontos
python src/analisar_sequencias.py suspeitas
python src/analisar_sequencias.py pose
python src/preparar_sequencias.py
python src/avaliar_sequencias.py --saida relatorio.json
python src/treinar_sequencias.py
python src/medir_latencia.py
streamlit run src/app.py
```

| Comando | O que faz |
| --- | --- |
| `coletar_sequencias.py` | grava repetições pela webcam. Argumentos: `--sinalizador` (obrigatório, `P01` a `P99`), `--rotulos`, `--subtipo` (obrigatório com `NENHUM`: `parada`, `entrada_saida`, `solto` ou `transicao`), `--reps` (padrão 30) e `--segundos` (padrão 3). Teclas: `C` inicia a contagem e a gravação, `A` aceita, `D` descarta e `ESC` encerra. Cada repetição aceita é salva na hora; uma barreira de qualidade reprova gravações com poucos quadros, mão ausente demais, taxa de quadros baixa ou sem movimento, e diz o motivo |
| `analisar_sequencias.py pontos` | classifica os 21 pontos por energia de movimento e pela acurácia de cada ponto isolado, para escolher quais seguir (`--sessao-teste` deixa uma sessão de fora do ranking) |
| `analisar_sequencias.py suspeitas` | lista traços distantes da mediana da classe ou errados na validação cruzada, com imagem em `data/sequencias/suspeitas/`; `--arquivar` move (nunca apaga) as repetições escolhidas, com o motivo |
| `analisar_sequencias.py pose` | mostra a letra estática que o MLP vê na primeira e na última pose de cada traço (diagnóstico da relação de `J` com `I`) |
| `preparar_sequencias.py` | recorta o gesto de cada repetição, monta os tensores e mostra o resumo e as dobras; não grava nada |
| `avaliar_sequencias.py` | validação cruzada em 5 dobras por repetição inteira, com acurácia balanceada, recall e F1 por classe, matriz de confusão e intervalo de 95% por reamostragem de repetições. `--sessao-teste S` treina nas outras sessões e testa em `S`; `--por-sinalizador` deixa um sinalizador de fora por vez. O relatório lista avisos de otimismo |
| `treinar_sequencias.py` | treina o classificador final com todas as repetições e salva em `models_seq/AAAAMMDD-HHMMSS/` (ver abaixo). Recusa treinar sem gravações de `NENHUM`; `--sinalizador P01` usa somente as daquele código. Não mede acerto: rode `avaliar_sequencias.py` antes |
| `medir_latencia.py` | mede p50 e p95 por quadro de `hands.process`, do MLP estático e do reconhecedor dinâmico, e imprime a regra do limite de 50 ms para decidir sobre DLL, ONNX ou TFLite. Sem câmera usa entradas aleatórias (`--camera N` usa quadros reais) |

#### Formato dos dados

Um arquivo `.npz` por repetição, em `data/sequencias/proprio/<P01>/<SINAL>/<AAAAMMDD-HHMMSS>_r<NN>.npz`, aberto em modo exclusivo (nunca sobrescreve):

* `pontos`: `float32` `[T, 21, 3]`, frações da imagem (x, y, z do MediaPipe Hands); quadro sem mão tem NaN nos 21 pontos;
* `t_ms`: `int64` `[T]`, relógio monotônico em milissegundos, estritamente crescente;
* `meta`: JSON com `versao_formato`, `layout` (`mao21`), `sinalizador`, `sinal`, `subtipo` (só em `NENHUM`), `rep`, `sessao`, `mao`, `data_hora`, `fps_medio`, `largura`, `altura`, `espelhado` (sempre 1, como nos sinais estáticos) e `versao_mediapipe`.

Gravação e leitura recusam sequência com tempo que não cresce, quadro com NaN em só parte dos pontos ou `espelhado` diferente de 1. Os 21 pontos são sempre gravados; a escolha dos pontos seguidos (hoje 8, 20 e 0, uma hipótese) é configuração do preparo e nunca altera o arquivo bruto.

`data/sequencias/` e `models_seq/` não são versionadas: contêm gravações de pessoas e modelos derivados delas. Cada pasta de `models_seq/` guarda `modelo.joblib` (pipeline do scikit-learn, com o padronizador dentro), `classes.json`, `config.json` (pontos, grade de tempo e constantes do segmentador usadas no treino) e `meta.json` (sinalizadores, repetições, versões e avisos). O arquivo `.joblib` é um pickle: abra apenas modelos gerados por você.

#### Como o aplicativo decide

1. A velocidade do conjunto dos 21 pontos (média dos 5 mais rápidos, em escalas da mão por segundo, numa janela de 150 ms) separa `PARADO` de `MOVENDO`, com histerese (entra acima de 0,8, sai abaixo de 0,4).
2. `PARADO`: o MLP estático responde, como antes.
3. `MOVENDO`: o MLP não é consultado e o texto recebe `NENHUM`, que zera a confirmação de uma pose em andamento.
4. Quando o movimento termina (300 ms parado) e o gesto está completo, o trecho passa pelo mesmo preparo do treino e o modelo dinâmico responde `J`, `Z` ou `NENHUM`. Só probabilidade acima de 0,9 vira letra, e ela entra direto no texto, sem as 15 repetições dos sinais estáticos (`APAGAR` remove a letra normalmente).
5. Um gesto incompleto (a mão saiu, ou passou de 4 s) é descartado, e o aplicativo mostra o motivo. Quadros com o mesmo milissegundo, ou que voltam no tempo, são ignorados.
6. A janela exibida mostra o traço dos últimos 1,5 s (azul lento, vermelho rápido) e, ao lado do texto, o estado e o último segmento classificado. Sem modelo dinâmico em `models_seq/`, a barra lateral avisa e o aplicativo segue só com as letras estáticas.

Todos os limiares acima (e os de qualidade da gravação) estão marcados `NAO_CALIBRADO` no código: são palpites razoáveis, nunca medidos com câmera e pessoas.

#### Limites

* Duas letras em sequência sem pausa de 300 ms entre elas viram um só segmento e uma é perdida.
* Se a mão parada em `I` precede o traço de `J`, o `I` pode ser digitado antes. O início do traço (o candidato a movimento, até 150 ms) já suprime o MLP estático e zera a contagem da pose, então a pose do começo do gesto não vira letra. Resta o caso em que a pose já completou os 16 quadros antes do gesto, ou os completa nos 1 a 2 quadros entre o primeiro deslocamento e a detecção do candidato (medido só com traços sintéticos); a medida com câmera está prevista no portão G3.
* Um tranco curto da mão parada, que não chega a ser gesto, também zera a contagem: a letra estática sai com atraso de cerca de 16 quadros (0,5 s a 30 Hz), mas não se perde.
* Pausa no meio do traço: o fim do gesto exige 300 ms de velocidade baixa, e a velocidade (janela de 150 ms) só cai cerca de meia janela depois de a mão parar. Em Z sintéticos (30, 24 e 15 Hz, 5 repetições por frequência), uma pausa de 400 a 450 ms no canto não parte o traço e o `Z` é digitado; uma de 500 ms o parte em dois segmentos em todos os 15 casos, e o `Z` só foi digitado em 10 deles (nos outros 5 nenhum pedaço passou de 0,9 de probabilidade). O treino parte do mesmo modo (usa o segmento mais longo), mas o resultado vale só para dados sintéticos; as gravações reais dirão qual pausa as pessoas fazem.
* Paridade entre treino e uso ao vivo: `tests/test_paridade.py` grava `J` e `Z` sintéticos a 30, 24 e 15 Hz (metade com buraco de 2 quadros), passa cada arquivo pelo preparo do treino e pelo reconhecedor quadro a quadro e exige tensor idêntico (diferença máxima 0). Isso prova que a entrada do modelo é a mesma, não que o modelo acerta com pessoas.
* Terminar o traço numa pose estável por 16 quadros digita a letra estática correspondente depois do `J` ou do `Z`.
* O resultado vale para quem gravou. Com um sinalizador, a validação não mede generalização, e os avisos do relatório e do treino dizem isso.
* Dados sintéticos (`src/sinteticos.py`) provam a mecânica (formato, recorte, divisão, arbitragem, relógio) e não provam acerto com pessoas.
* Comparação com GRU, LSTM e CNN 1D (passo 13 do plano) não foi implementada; só se justifica se a meta do portão G2 não for atingida.
* Latência medida sem câmera nesta máquina, em 19/12/2026, com 100 quadros: `hands.process` sobre imagem aleatória, p50 16,8 ms e p95 17,6 ms (sem mão detectada, portanto subestimado); MLP estático, p50 6,4 ms e p95 6,8 ms com a chamada direta `modelo(x, training=False)` (`modelos.prever_um_quadro`, usada no aplicativo e no medidor), contra p50 53,3 ms e p95 55,4 ms do `modelo.predict` medido antes da troca; reconhecedor dinâmico, p95 0,07 ms por quadro. A soma dos p95 é 24,4 ms, abaixo do limite provisório de 50 ms, então DLL, ONNX e TFLite não se justificam por esta medida; ela não inclui câmera, captura nem desenho, e a medida com a câmera ligada está prevista no portão G3.

#### O que falta medir com câmera (portões)

Nenhum dos itens abaixo foi verificado; o código está pronto para eles.

1. **G1, gravação:** com a webcam, 3 repetições aceitas devem gerar 3 arquivos válidos, e fechar a janela no meio não pode perder as já gravadas.
2. **G2, dados e validação:** gravar 30 repetições válidas de `J`, 30 de `Z` e 60 de `NENHUM` por sinalizador, com pelo menos 2 sinalizadores e uma segunda sessão em outro dia. Meta proposta: recall de `J` e de `Z` de pelo menos 90% e `NENHUM` previsto como `J` ou `Z` em no máximo 5%, com intervalo de 95%. Se não for atingida, o passo 13 passa a valer.
3. **G3, aplicativo ao vivo:** 18 de 20 `J` e 18 de 20 `Z` digitados; nenhum `J` ou `Z` espúrio em 60 s de mão parada e em 60 s de movimentos soltos; `I` extra antes de `J` em até 2 de 20; acurácia do MLP estático nas 24 letras restantes com queda máxima de 1 ponto em relação à medida antes da mudança; latência p50 e p95 com a câmera, a mão à vista e o dinâmico ligado.
4. **Calibração:** limiares do segmentador, probabilidade mínima do dinâmico, pontos seguidos e limite de 50 ms.
5. **Intérprete:** confirmar a forma real de `J` e de `Z` e a relação de `J` com `I`.

### Testes

```powershell
python -m unittest discover -s tests
```

## Resultados e limitações

Com a base inicial, o treino registrou acurácia de 100% na validação e no teste (1.680 amostras cada). **Esse número não mede generalização** e não indica como o sistema se comporta com outra pessoa ou em outra condição:

* a base inicial é de um único autor, com 500 quadros por sinal, muito semelhantes entre si;
* treino, validação e teste saem das mesmas gravações; a divisão por blocos reduz a repetição de quadros vizinhos, mas não muda a pessoa, a câmera nem o ambiente;
* não há avaliação com um sinalizador deixado de fora do treino.

Outras limitações:

* uma mão; o movimento só é considerado para `J` e `Z` (e ainda sem medida com câmera); expressão facial e posição em relação ao corpo não são considerados;
* a base inicial não registra qual mão foi usada; o uso com a outra mão não foi avaliado;
* a rede sempre escolhe uma das classes, mesmo para uma pose que não é sinal; o limiar de 98% reduz, mas não elimina, falsas detecções.

Versões anteriores deste documento e o artigo abaixo descrevem uma etapa anterior do projeto, em que as linhas eram sorteadas entre treino e teste e o teste servia também de validação. As acurácias daquela etapa não devem ser usadas como medida de desempenho.

## Estrutura

```
src/               aplicativo, menu de gravação, coletores, sinais personalizados, preparo, treino, reconhecedor e módulos comuns
tests/             testes automatizados
data/pontos/       base inicial e, localmente, as sessões gravadas
data/sinais_personalizados.json  sinais do grupo (gerado por sinais.py)
data/imagens/      imagens (não usadas pelos programas)
data/letras/       CSVs por letra (não usados pelos programas)
data/legado/       base anterior (não usada pelos programas)
docs/              artigo, referências e planos
data/sequencias/   gravações de J, Z e NENHUM (locais, fora do git)
models/            modelos treinados (gerados, fora do git)
models_seq/        modelos dinâmicos de J e Z (gerados, fora do git)
data_ready/        dados preparados (gerados, fora do git)
```

## Documentos

* [Artigo do projeto](./docs/artigo/Reconhecimento_de_LIBRAS_em_Tempo_Real_via_MLP.pdf) (etapa anterior; ver a ressalva acima).
* [Pacote compactado no Google Drive](https://drive.google.com/file/d/1BEnWo_EjBWr_MwHuhXDqhUMb7cmvtFQx/view?usp=sharing) (etapa anterior; o conteúdo não foi conferido nesta revisão).

---

Projeto de Inteligência Artificial II, FHO, 2026.
