"""Optional: score the traditional pipeline with RAGAS (context recall and precision,
faithfulness, answer relevancy). Install first:
    pip install ragas langchain-anthropic langchain-google-genai
Run from the repo root:  python -m evals.run_ragas
Checked with ragas 0.4.4 (uses the older metric imports, supported until ragas 1.0).
"""
import os

from ragas import EvaluationDataset, evaluate, metrics as m
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from .common import backend, load_gold, pdf_uuids_from_db, require_pdfs


def main():
    retrieval, llm, config = backend("retrieval"), backend("llm"), backend("config").config
    os.environ.setdefault("GOOGLE_API_KEY", config.GEMINI_API_KEY)
    rows = [r for r in load_gold(answer_types=("text", "mixed")) if r["reference_answer"]]
    uuids = pdf_uuids_from_db()
    require_pdfs(rows, uuids)

    data = []
    for r in rows:
        passages = retrieval.vector_search(r["question"], pdf_uuid=uuids[r["pdf"]])["passages"]
        data.append({"user_input": r["question"],
                     "response": llm.generate_answer(r["question"], passages)["text"],
                     "retrieved_contexts": [p["text"] for p in passages],
                     "reference": r["reference_answer"]})

    judge = LangchainLLMWrapper(ChatAnthropic(model=config.ANTHROPIC_MODEL, api_key=config.ANTHROPIC_API_KEY))
    emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model=f"models/{config.EMBEDDING_MODEL}"))
    metrics = [m.LLMContextRecall(), m.LLMContextPrecisionWithReference(), m.Faithfulness(), m.ResponseRelevancy()]
    result = evaluate(EvaluationDataset.from_list(data), metrics=metrics, llm=judge, embeddings=emb)
    print(result)
    result.to_pandas().to_csv("evals/results_ragas.csv", index=False)
    print("Saved evals/results_ragas.csv")


if __name__ == "__main__":
    main()
