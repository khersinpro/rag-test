import { Document } from "@langchain/core/documents";
import { InMemoryStore } from "@langchain/core/stores";
import { OpenAIEmbeddings } from "@langchain/openai";
import { ParentDocumentRetriever } from "langchain/retrievers/parent_document";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { readFileSync } from "fs";
import { join } from "path";
import dotenv from "dotenv";
dotenv.config();

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;

// 1. Initialisation des composants de base
const vectorstore = new MemoryVectorStore(new OpenAIEmbeddings({
  apiKey: OPENAI_API_KEY,
  modelName: "text-embedding-3-small",
}));

// 2. Initialisation du byteStore en mémoire (DB Document)
const byteStore = new InMemoryStore<Uint8Array>();

// 2. Définition des stratégies de division
// Diviseur pour les documents parents (morceaux plus grands)
// Non obligatoire si on veut tout mettre dans un seul document parent
// Sinon cela permet de réduire la taille des documents parents et d'augmenter la taille des "super-documents enfants"
const parentSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 2000,
  chunkOverlap: 200,
});

// Diviseur pour les documents enfants (petits morceaux pour l'indexation)
const childSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 400,
  chunkOverlap: 50,
});

// 3. Création du ParentDocumentRetriever
export const retriever = new ParentDocumentRetriever({
  vectorstore,
  byteStore,
  parentSplitter,
  childSplitter,
});

// 4. Chargement et ajout des documents Markdown
const docsPath = join(process.cwd(), "docs");
const markdownFiles = [
  "intelligence-artificielle.md",
  "machine-learning.md", 
  "impact-business.md",
  "ethique-ia.md",
  "futur-ia.md"
];

const docs = markdownFiles.map(filename => {
  const filePath = join(docsPath, filename);
  const content = readFileSync(filePath, "utf-8");
  return new Document({
    pageContent: content,
    metadata: { 
      source: filename,
      type: "markdown"
    },
  });
});

export async function loadDocuments() {
  await retriever.addDocuments(docs);
  console.log("Documents ingérés avec succès !");
}
