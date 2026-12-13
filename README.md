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

A lista de sinais aceitos está em `src/vocabulario.json`.

| Rótulo | Efeito no texto | Situação |
| --- | --- | --- |
| `A` a `Z` | acrescenta a letra | presente na base inicial |
| `ESPACO` | acrescenta um espaço | presente na base inicial |
| `APAGAR` | remove o último item (letra, espaço ou frase inteira) | presente na base inicial |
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
| `--amostras` | amostras por rótulo; padrão 500 |

Teclas, com a janela do coletor em foco: `C` grava, `P` passa ao próximo rótulo e `ESC` encerra. Fechar a janela também encerra.

Cada execução cria um arquivo novo em `data/pontos/sessoes/`, gravado linha a linha. Nenhum arquivo anterior é sobrescrito. Essa pasta não é versionada, por conter dados de pessoas; faça cópia de segurança. A coleta com outras pessoas depende de consentimento e, para fins de pesquisa, de avaliação ética.

Grave ao menos 200 amostras seguidas de cada rótulo. Blocos menores vão somente para o treino, e o preparo é interrompido se algum rótulo ficar sem validação ou teste.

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
src/               aplicativo, coletor, preparo, treino e módulos comuns
tests/             testes automatizados
data/pontos/       base inicial e, localmente, as sessões gravadas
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
