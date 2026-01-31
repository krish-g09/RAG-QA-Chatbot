from ragas import evaluate
from ragas.metrics import _faithfulness, _answer_relevance, _context_recall
from datasets import Dataset

def evaluvate_rag_pipeline(pipeline, test_questions, ground_truths):
    results = []
    for question, ground_truth in zip(test_questions,ground_truths):
        result = pipeline.query(question)
        results.append({
            "question": question,
            "answer": result["answer"],
            "contexts": [doc.page_content for doc in result["Source_documents"]],
            "ground_truth": ground_truth
        })
    
    dataset = Dataset.from_list(results)
    score = evaluate(
        dataset,
        metrics=[_faithfulness,_answer_relevance,_context_recall]
    )

    return score
