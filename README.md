# LibrasLens: reconhecimento de sinais estáticos de Libras

O LibrasLens captura a mão pela webcam, reconhece sinais estáticos da Língua Brasileira de Sinais (Libras) e monta um texto, que pode ser convertido em voz. O reconhecimento usa uma rede Multilayer Perceptron (MLP) sobre os pontos da mão detectados pelo MediaPipe Hands, um quadro por vez.

## Equipe e orientação

* **Integrante:** Guilherme Augusto Scaglia.
* **Instituição:** Engenharia da Computação, Fundação Hermínio Ometto (FHO).
* **Orientador:** Prof. Renato Cagnin.

## Funcionamento

1. **Extração:** o MediaPipe Hands localiza 21 pontos de uma mão, o que gera 63 valores (x, y, z).
2. **Normalização:** os pontos são centrados no pulso e divididos pela distância entre o pulso e a base do dedo médio. Isso reduz o efeito da posição na tela e da distância até a câmera.
3. **Classificação:** uma MLP com camadas de 128, 64 e 32 neurônios, com `BatchNormalization` e `Dropout`, atribui o sinal.
4. **Texto e voz:** o sinal é confirmado quando se repete com confiança acima de 98%. Após 7 segundos sem mão na imagem, o texto é lido pelo `gTTS`.

## Vocabulário

A base fixa (alfabeto e comandos) está em `src/vocabulario.json` e não pode ser redefinida nem removida por comando. Sinais do grupo ficam em `data/sinais_personalizados.json`, criado e editado por `src/sinais.py` (ver "Sinais personalizados").

| Rótulo | Efeito no texto | Situação |
| --- | --- | --- |
| `A` a `Z` | acrescenta a letra | presente na base inicial |
| `ESPACO` | acrescenta um espaço | presente na base inicial |
| `APAGAR` | remove o último item (letra, espaço ou frase inteira) | presente na base inicial |
| `NENHUM` | nenhum: mão em repouso; zera a confirmação em andamento | exige coleta e novo treino (ver "Classe NENHUM") |
| `EU_TE_AMO` | acrescenta "Eu te amo" | exige coleta e novo treino |
| `OLA`, `TUDO_BEM` | nenhum | marcados como sinais com movimento; não são gravados nem reconhecidos |

Uma letra mantida diante da câmera se repete. Uma frase entra uma única vez e só se repete depois que a pose é desfeita.

A classificação de cada sinal como estático ou com movimento é uma suposição do projeto e não foi validada por intérprete nem por referência de Libras.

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

O rótulo usa maiúsculas, dígitos e `_`, começando por letra; não pode repetir um rótulo existente (as letras e os comandos são protegidos) e o texto falado não pode ser vazio (só os comandos da base, como `APAGAR` e `NENHUM`, são mudos). `--modo movimento` registra o sinal, mas ele só será reconhecido quando existir o modelo de sequências; hoje não é gravado nem reconhecido. `listar` mostra os sinais de movimento como "aguardando modelo de sequências", e o aplicativo os lista na barra lateral. `remover` recusa o sinal que já tem dados gravados na base inicial ou em `data/pontos/sessoes/`, e informa o arquivo; apague ou mova esse arquivo antes.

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
* movimento não é reconhecido; o modelo avalia um quadro por vez. `pontos.velocidade_pulso` mede o movimento do pulso numa sequência de quadros, mas ainda não é usada pelo aplicativo, pois o limiar depende de calibração com câmera;
* com poucas amostras do sinal novo, o preparo recusa o rótulo (mínimo de 200 seguidas para validação e teste);
* a validação usa a mesma pessoa e a mesma sessão, portanto `conferir` pode dar falso alívio; só gravações de outras pessoas medem a confusão de verdade;
* nada disso foi testado com webcam nesta etapa.

### 2. Preparo

```powershell
python src/preprocessar.py
```

Junta a base inicial às sessões e gera `data_ready/`. A divisão em treino, validação e teste (70/15/15) é feita por blocos de tempo, para cada arquivo e rótulo, com 15 quadros descartados antes da validação e antes do teste. Somente com a base inicial, o resultado é de 9.800 amostras de treino, 1.680 de validação, 1.680 de teste e 840 descartadas.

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

* apenas sinais estáticos e uma mão; movimento, expressão facial e posição em relação ao corpo não são considerados;
* a base inicial não registra qual mão foi usada; o uso com a outra mão não foi avaliado;
* a rede sempre escolhe uma das classes, mesmo para uma pose que não é sinal; o limiar de 98% reduz, mas não elimina, falsas detecções.

Versões anteriores deste documento e o artigo abaixo descrevem uma etapa anterior do projeto, em que as linhas eram sorteadas entre treino e teste e o teste servia também de validação. As acurácias daquela etapa não devem ser usadas como medida de desempenho.

## Estrutura

```
src/               aplicativo, coletor, sinais personalizados, preparo, treino e módulos comuns
tests/             testes automatizados
data/pontos/       base inicial e, localmente, as sessões gravadas
data/sinais_personalizados.json  sinais do grupo (gerado por sinais.py)
data/imagens/      imagens (não usadas pelos programas)
data/letras/       CSVs por letra (não usados pelos programas)
data/legado/       base anterior (não usada pelos programas)
docs/              artigo, referências e planos
models/            modelos treinados (gerados, fora do git)
data_ready/        dados preparados (gerados, fora do git)
```

## Documentos

* [Artigo do projeto](./docs/artigo/Reconhecimento_de_LIBRAS_em_Tempo_Real_via_MLP.pdf) (etapa anterior; ver a ressalva acima).
* [Pacote compactado no Google Drive](https://drive.google.com/file/d/1BEnWo_EjBWr_MwHuhXDqhUMb7cmvtFQx/view?usp=sharing) (etapa anterior; o conteúdo não foi conferido nesta revisão).

---

Projeto de Inteligência Artificial II, FHO, 2026.
