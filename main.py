import pandas as pd
from nltk.tokenize import word_tokenize
from functools import partial
from gensim.models import Word2Vec
from gensim.models.doc2vec import TaggedDocument
from gensim.models import Doc2Vec
import nltk
import re
from nltk.corpus import stopwords
import unidecode
import tensorflow_hub as hub
import tensorflow as tf




nltk.download('punkt')

url = 'https://raw.githubusercontent.com/Mirlaa/NLP-trabalhando-similaridade-sentencas/refs/heads/main/reviews_zoop.csv'

dados = pd.read_csv(url)

print(dados)

word_tokenize_pt = partial(word_tokenize, language = 'portuguese')

modelo = Word2Vec(sentences = dados['review'].apply(word_tokenize_pt), 
                  vector_size=100, min_count = 1, window= 5, workers = 1, seed= 45)

print(modelo.wv.most_similar('entrega'))
print(modelo.wv.most_similar('vendedor'))

print(modelo.wv.most_similar('produto'))

dados['review_token'] = dados['review'].apply(word_tokenize_pt)

dados_tag = [TaggedDocument(words=linha['review_token'], tags=[str(i)]) for i, linha in dados.iterrows()]

modelo = Doc2Vec(dados_tag, vector_size = 100, min_count = 2, window = 2, 
                 workers = 1, seed = 45, epochs = 20)

vetor_inferido = modelo.infer_vector(['entrega'])
print(vetor_inferido)

frases_similares = modelo.dv.most_similar([vetor_inferido], topn = 5)
print(frases_similares)

for idx, similaridade in frases_similares:
    print(f"Review: {dados.iloc[int(idx)]['review']} - Similaridade: {similaridade:.4f}")

nltk.download('stopwords')

def tratamento_inicial(texto):
    texto = re.sub(r'\W',' ', texto.lower())
    tokens = word_tokenize_pt(texto)
    stop_words = set(stopwords.words('portuguese'))
    stop_words.discard('não')

    return ' '.join([w for w in tokens if w not in stop_words])

dados['tratamento_1'] = dados['review'].apply(tratamento_inicial)

print(dados['tratamento_1'])

sem_acentos = [unidecode.unidecode(texto) for texto in dados['tratamento_1']]
dados['tratamento_2'] = sem_acentos

dados['review_token'] = dados['tratamento_2'].apply(word_tokenize_pt)
dados_tag = [TaggedDocument(words=linha['review_token'], tags = [str(i)]) for i,linha in dados.iterrows()]

modelo = Doc2Vec(dados_tag, vector_size = 100, min_count = 2, window= 2, 
                 workers = 1, seed = 45)

frases_similares = modelo.dv.most_similar([modelo.infer_vector(['entrega'])], topn=5)

for idx, similaridade in frases_similares:
    print(f'Review: {dados.iloc[int(idx)]['tratamento_2']} - Similaridade: {similaridade:.4f}')

df = dados.drop_duplicates(subset = ['tratamento_2'])
print(df)

df= df[df['tratamento_2'] != '']


def normalizar_repeticoes(texto):
    return re.sub(r'(?!rr|ss)(.)\1+', r'\1', texto)

df['tratamento_3'] = df['tratamento_2'].apply(normalizar_repeticoes)

df.reset_index(drop = True, inplace= True)

import stanza
stanza.download('pt')

nlp = stanza.Pipeline('pt', processors='tokenize,lemma', use_gpu=False,
                      batch_size = 64, n_process = 4)


def lematizar_texto(textos):
    texto_lematizados = []

    for texto in textos:
        doc_frase = nlp(texto)
        frase_lematizada = ' '.join([palavra.lemma for frase in doc_frase.sentences for palavra in frase.words])
        texto_lematizados.append(frase_lematizada)

    return texto_lematizados

textos = ['gostei muito experiencia comprar',

          'minha filha gostou produto',

          'compra foi facil compra rapida']
lematizar_texto(textos)

df['tratamento_4'] = lematizar_texto(df['tratamento_3'])

print(df['tratamento_4'])

df_lem = df.drop_duplicates(subset = ['tratamento_4'])
print(df_lem)

df_lem.reset_index(drop=True, inplace=True)

df_lem['review_token'] = df_lem['tratamento_4'].apply(word_tokenize_pt)
dados_tag = [TaggedDocument(words=linha['review_token'], tags=[str(i)]) for i, linha in df_lem.iterrows()]

modelo = Doc2Vec(dados_tag, vector_size=100, min_count = 2, window = 2, workers = 1, seed = 45, epochs = 20)

frases_similares = modelo.dv.most_similar([modelo.infer_vector(['entrega'])], topn = 5)
for idx, similaridade in frases_similares:
    print(f'Review: {df_lem.iloc[int(idx)]['tratamento_4']} - Similaridade: {similaridade:.4f}')

modelo = Doc2Vec(vector_size = 300, min_count = 2,
                 window=5, workers = 1, seed=45, epochs = 15)

modelo.build_vocab(dados_tag)

modelo.train(dados_tag, total_examples= modelo.corpus_count, epochs = modelo.epochs)

frases_similares = modelo.dv.most_similar([modelo.infer_vector(['vendedor'])],topn=5)

for idx, similaridade in frases_similares:
    print(f"Review: {df_lem.iloc[int(idx)]['tratamento_1']} - Similaridade: {similaridade:.4f}")

frases_similares = modelo.dv.most_similar([modelo.infer_vector(['reputacao loja'])],topn=5)

for idx, similaridade in frases_similares:
    print(f"Review: {df_lem.iloc[int(idx)]['tratamento_1']} - Similaridade: {similaridade:.4f}")


modulo_url = 'https://tfhub.dev/google/universal-sentence-encoder/4'

modelo = hub.load(modulo_url)

print(modelo)

reviews = df['tratamento_3'].tolist()
reviews_emb = modelo(reviews)
print(reviews_emb)


from sklearn.metrics.pairwise import cosine_similarity

cosine_similarity(reviews_emb)

import numpy as np

def sentencas_similares(tema, reviews, reviews_emb ,top_n = 5):
    tema_emb = modelo([tema])
    similaridades = cosine_similarity(tema_emb, reviews_emb).flatten()

    indices_similares = np.argsort(-similaridades)

    for idx in indices_similares[:top_n]:
        print(f'Review {reviews[idx]} - Similaridade : {similaridades[idx]:.4f}')

sentencas_similares('entrega', reviews, reviews_emb)

sentencas_similares('reputação loja', reviews, reviews_emb, top_n = 10)

def tratar_texto(texto):
  texto = re.sub(r'\W', ' ', texto.lower())

  word_tokenize_pt = partial(word_tokenize, language='portuguese')
  tokens = word_tokenize_pt(texto)
  stop_words = set(stopwords.words('portuguese'))
  stop_words.discard('não')
  tokens = [w for w in tokens if w not in stop_words]

  texto_sem_acentos = unidecode.unidecode(' '.join(tokens))

  texto_normalizado = re.sub(r'(?!rr|ss)(.)\1+', r'\1', texto_sem_acentos)
  return texto_normalizado

dados_teste = pd.read_csv(url)
dados_teste['review'].apply(tratar_texto)

def process_csv(arquivo, tema):
    if isinstance(arquivo, str):
        df = pd.read_csv(arquivo)
    else:
        df = pd.read_csv(arquivo.name)

    df['review_tratada'] = df['review'].apply(tratar_texto)

    df = df[df['review_tratada'] != ""]
    df.drop_duplicates(subset = ['review_tratada'], inplace = True)

    reviews_emb = modelo(df['review_tratada'].tolist())
    tema_emb = modelo([tema])

    similaridades = cosine_similarity(tema_emb, reviews_emb).flatten()
    top_indices = np.argsort(-similaridades)
    similar_reviews = df[['nota_review','review']].iloc[top_indices]

    similar_df = similar_reviews.head(200)

    nome_arquivo = f'reviews_similares_{tema}.csv'
    similar_reviews.to_csv(nome_arquivo)

    return similar_df, nome_arquivo

df, arquivo = process_csv(url,'entrega')

print(df)


