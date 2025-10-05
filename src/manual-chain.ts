import { RunnableSequence } from "@langchain/core/runnables";
import { loadDocuments, retriever } from "./ingestion";
import { ChatOpenAI } from "@langchain/openai";
import dotenv from "dotenv";
import { ChatPromptTemplate } from "@langchain/core/prompts";
dotenv.config();

dotenv.config();
async function main() {
  await loadDocuments();
  const model = new ChatOpenAI({
    apiKey: process.env.OPENAI_API_KEY,
    modelName: "gpt-4o-mini",
    temperature: 0,
  });

  // 1. Première étape : Optimisation de la question
  const firstStep = async (input: { question: string }): Promise<string> => {
    const prompt = ChatPromptTemplate.fromTemplate(
      `
        Tu dois optimiser la question de l'utilisateur pour une meilleure recherche vectorielle.
        Question de l'utilisateur: {question}
        Question optimisée:
        `
    ).pipe(model);
    const result = await prompt.invoke({ question: input.question });
    return result.text;
  };

  // 2. Deuxième étape : Récupération des documents
  const secondStep = async (input: {
    optimizedQuestion: string;
    question: string;
  }): Promise<string> => {
    const docs = await retriever.invoke(input.optimizedQuestion);
    return docs.map((doc) => doc.pageContent).join("\n\n");
  };

  // 3. Troisième étape : Réponse à la question
  const thirdStep = async (input: {
    context: string;
    question: string;
  }): Promise<string> => {
    const prompt = ChatPromptTemplate.fromTemplate(
      `
            Tu dois répondre à la question de l'utilisateur en vous basant sur le contexte suivant:
            Contexte: {context}
            Question: {question}
            Réponse:
        `
    ).pipe(model);
    const result = await prompt.invoke({
      context: input.context,
      question: input.question,
    });
    return result.text;
  };

  const basicRagChain = RunnableSequence.from([
    {
      question: (input: { question: string }) => input.question,
      optimizedQuestion: firstStep,
    },
    {
      optimizedQuestion: (input: { optimizedQuestion: string }) =>
        input.optimizedQuestion,
      question: (input: { question: string }) => input.question,
      context: secondStep,
    },
    {
      context: (input: { context: string }) => input.context,
      question: (input: { question: string }) => input.question,
      response: thirdStep,
    },
  ]);

  const result = await basicRagChain.invoke({
    question: "Quelle est le futur de l'IA?",
  });

  console.log({ resultats: result });
}

main().catch(console.error);
