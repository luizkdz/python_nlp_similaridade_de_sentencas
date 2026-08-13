"# python_nlp_similaridade_de_sentencas" 

# Análise de Similaridade de Reviews com NLP

Projeto de **Processamento de Linguagem Natural (NLP)** desenvolvido em Python para analisar reviews de clientes e encontrar textos semanticamente semelhantes a partir de um determinado tema ou palavra-chave.

O projeto explora diferentes técnicas de **representação vetorial de textos**, passando por pré-processamento, Word2Vec, Doc2Vec e **Universal Sentence Encoder (USE)**, utilizando similaridade de cosseno para identificar as reviews mais relacionadas a um determinado assunto.

## 🎯 Objetivo

O objetivo principal é transformar reviews textuais em representações numéricas (**embeddings**) e utilizar essas representações para encontrar as avaliações mais semelhantes a um determinado tema.

Por exemplo, ao utilizar o tema:

```text
entrega
```

o sistema consegue retornar reviews relacionadas ao assunto e classificá-las de acordo com o grau de similaridade.

O projeto também permite processar um arquivo CSV externo e gerar um novo arquivo contendo as reviews mais semelhantes ao tema informado.

## 🧠 Técnicas utilizadas

O projeto implementa diferentes abordagens de NLP:

* **Tokenização** de textos em português
* Remoção de **stopwords**
* Remoção de caracteres especiais
* Remoção de acentos
* Normalização de caracteres repetidos
* **Lematização** utilizando Stanza
* **Word2Vec**
* **Doc2Vec**
* **Universal Sentence Encoder (USE)**
* **Embeddings de sentenças**
* **Similaridade de cosseno**
* Ranking das reviews mais semelhantes

## 📊 Dataset

O projeto utiliza um dataset de reviews disponibilizado no GitHub:

```text
https://raw.githubusercontent.com/Mirlaa/NLP-trabalhando-similaridade-sentencas/refs/heads/main/reviews_zoop.csv
```

O dataset contém avaliações de clientes, incluindo informações como:

* `review` — texto da avaliação
* `nota_review` — nota atribuída à avaliação

## 🔄 Pipeline de processamento

O processamento das reviews ocorre em diferentes etapas.

### 1. Carregamento dos dados

Os dados são carregados utilizando Pandas:

```python
dados = pd.read_csv(url)
```

### 2. Tokenização

As reviews são divididas em tokens utilizando o NLTK:

```python
word_tokenize_pt = partial(
    word_tokenize,
    language='portuguese'
)
```

### 3. Word2Vec

Inicialmente é treinado um modelo Word2Vec para representar palavras em vetores:

```python
modelo = Word2Vec(
    sentences=dados['review'].apply(word_tokenize_pt),
    vector_size=100,
    min_count=1,
    window=5,
    workers=1,
    seed=45
)
```

Com isso, é possível consultar palavras semanticamente próximas:

```python
modelo.wv.most_similar('entrega')
modelo.wv.most_similar('vendedor')
modelo.wv.most_similar('produto')
```

## 📚 Doc2Vec

Além da representação individual das palavras, o projeto utiliza **Doc2Vec** para representar documentos/reviews inteiras.

Cada review recebe uma identificação própria:

```python
TaggedDocument(
    words=linha['review_token'],
    tags=[str(i)]
)
```

O modelo pode então encontrar reviews semanticamente semelhantes a um vetor inferido:

```python
vetor_inferido = modelo.infer_vector(['entrega'])

frases_similares = modelo.dv.most_similar(
    [vetor_inferido],
    topn=5
)
```

O resultado apresenta a review e seu respectivo grau de similaridade.

## 🧹 Pré-processamento

O projeto possui uma etapa de limpeza e normalização dos textos.

### Remoção de caracteres especiais

```python
texto = re.sub(r'\W', ' ', texto.lower())
```

### Remoção de stopwords

São utilizadas as stopwords em português disponibilizadas pelo NLTK.

Uma exceção é criada para preservar a palavra **"não"**, já que ela pode alterar significativamente o significado de uma avaliação:

```python
stop_words.discard('não')
```

### Remoção de acentos

Utilizando `unidecode`:

```python
unidecode.unidecode(texto)
```

Por exemplo:

```text
"ótimo produto"
```

pode ser convertido para:

```text
"otimo produto"
```

### Normalização de repetições

O projeto também reduz repetições excessivas de caracteres:

```python
def normalizar_repeticoes(texto):
    return re.sub(r'(?!rr|ss)(.)\1+', r'\1', texto)
```

Isso ajuda a normalizar textos como:

```text
"muuuuuito bom"
```

para uma representação mais adequada ao processamento.

## 📝 Lematização

Após o pré-processamento, é utilizada a biblioteca **Stanza** para realizar lematização em português.

```python
stanza.download('pt')

nlp = stanza.Pipeline(
    'pt',
    processors='tokenize,lemma',
    use_gpu=False,
    batch_size=64,
    n_process=4
)
```

A lematização permite transformar diferentes formas de uma palavra em seu lema.

Por exemplo, palavras relacionadas a diferentes flexões podem ser reduzidas a uma representação comum.

## 🧬 Universal Sentence Encoder

A principal abordagem de representação semântica do projeto utiliza o **Universal Sentence Encoder**, disponibilizado pelo TensorFlow Hub.

```python
modulo_url = 'https://tfhub.dev/google/universal-sentence-encoder/4'

modelo = hub.load(modulo_url)
```

As reviews são transformadas em embeddings:

```python
reviews = df['tratamento_3'].tolist()

reviews_emb = modelo(reviews)
```

Cada review passa a ser representada por um vetor numérico que captura informações semânticas do texto.

## 📐 Similaridade de cosseno

Para comparar os embeddings das reviews é utilizada a similaridade de cosseno:

```python
from sklearn.metrics.pairwise import cosine_similarity
```

O cálculo permite determinar o quanto dois vetores estão semanticamente próximos.

A função principal para busca de reviews semelhantes é:

```python
def sentencas_similares(
    tema,
    reviews,
    reviews_emb,
    top_n=5
):
```

Exemplo:

```python
sentencas_similares(
    'entrega',
    reviews,
    reviews_emb
)
```

Ou:

```python
sentencas_similares(
    'reputação loja',
    reviews,
    reviews_emb,
    top_n=10
)
```

O resultado apresenta as reviews mais relacionadas ao tema informado.

## 📁 Processamento de novos arquivos

O projeto também possui uma função para receber um arquivo CSV e procurar reviews semelhantes a um tema:

```python
process_csv(arquivo, tema)
```

A função:

1. Carrega o CSV;
2. Realiza o tratamento das reviews;
3. Remove textos vazios;
4. Remove reviews duplicadas;
5. Gera os embeddings;
6. Calcula a similaridade com o tema;
7. Ordena os resultados;
8. Seleciona as reviews mais semelhantes;
9. Salva os resultados em um novo CSV.

Exemplo:

```python
process_csv(url, 'entrega')
```

O resultado é salvo em um arquivo semelhante a:

```text
reviews_similares_entrega.csv
```

## 🛠️ Tecnologias utilizadas

| Tecnologia     | Utilização                        |
| -------------- | --------------------------------- |
| Python         | Linguagem principal               |
| Pandas         | Manipulação dos dados             |
| NLTK           | Tokenização e stopwords           |
| Gensim         | Word2Vec e Doc2Vec                |
| Unidecode      | Remoção de acentos                |
| Regex          | Limpeza e normalização dos textos |
| Stanza         | Lematização                       |
| TensorFlow     | Processamento dos embeddings      |
| TensorFlow Hub | Universal Sentence Encoder        |
| Scikit-learn   | Similaridade de cosseno           |
| NumPy          | Operações numéricas               |

## 📦 Instalação

Recomenda-se utilizar um ambiente virtual:

```bash
python -m venv .venv
```

No Windows:

```bash
.venv\Scripts\activate
```

No Linux/macOS:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install pandas nltk gensim unidecode tensorflow tensorflow-hub stanza scikit-learn numpy
```

Após instalar o Stanza, o modelo de português será baixado pelo próprio código:

```python
stanza.download('pt')
```

O NLTK também realiza o download dos recursos necessários:

```python
nltk.download('punkt')
nltk.download('stopwords')
```

## ▶️ Execução

Execute o arquivo Python:

```bash
python main.py
```

O projeto realiza os experimentos com:

* Word2Vec;
* Doc2Vec;
* pré-processamento;
* lematização;
* Universal Sentence Encoder;
* similaridade semântica;
* geração de CSV com resultados.

## 📌 Exemplo de resultado

Para uma consulta como:

```text
entrega
```

o sistema pode retornar algo semelhante a:

```text
Review: A entrega foi rápida e o produto chegou em perfeito estado.
Similaridade: 0.8241
```

As reviews são ordenadas de acordo com sua similaridade em relação ao tema pesquisado.

## 🔬 Comparação das abordagens

O projeto permite observar diferenças entre modelos tradicionais de NLP e modelos de embeddings de sentenças.

### Word2Vec

Representa **palavras individualmente** e permite encontrar palavras semanticamente próximas.

### Doc2Vec

Estende a ideia para representar **documentos ou reviews inteiras**.

### Universal Sentence Encoder

Representa **sentenças e textos completos** em embeddings semânticos, sendo utilizado neste projeto para realizar a busca de reviews relacionadas a um determinado tema.

Essa comparação permite observar, na prática, diferentes estratégias de representação textual utilizadas em NLP.

## 🚀 Possíveis melhorias

Algumas evoluções possíveis para o projeto:

* Criar uma interface utilizando **Streamlit**;
* Permitir upload de CSV pelo usuário;
* Permitir que o usuário informe o tema diretamente pela interface;
* Exibir gráficos de similaridade;
* Comparar diferentes modelos de embeddings;
* Utilizar modelos específicos para português;
* Implementar busca semântica com banco vetorial;
* Criar uma API REST para disponibilizar o modelo;
* Utilizar FAISS ou outro mecanismo de busca vetorial;
* Salvar os embeddings para evitar recalcular os vetores;
* Criar testes automatizados para o pipeline de processamento.

## 📖 Conceitos estudados

Este projeto aborda conceitos importantes de **Processamento de Linguagem Natural e Machine Learning**, como:

* Tokenização;
* Stopwords;
* Normalização textual;
* Lematização;
* Word Embeddings;
* Document Embeddings;
* Sentence Embeddings;
* Similaridade semântica;
* Similaridade de cosseno;
* Busca por similaridade;
* Pré-processamento de dados textuais.

## 📄 Licença

Este projeto foi desenvolvido para fins de estudo e experimentação com técnicas de NLP e análise de similaridade textual.
