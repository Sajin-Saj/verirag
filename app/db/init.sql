-- Runs once, on first startup of an empty postgres data volume.

-- 1. Enable the pgvector extension (adds the `vector` type + distance operators).
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. One row per uploaded document.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL,
    access_role TEXT NOT NULL DEFAULT 'public',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Chunks of documents: text + embedding + keyword index + RBAC role.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    page        INT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    access_role TEXT NOT NULL DEFAULT 'public',
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

-- 4. HNSW index: fast approximate nearest-neighbour search by cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- 5. GIN index: makes keyword search (`tsv @@ query`) fast.
CREATE INDEX IF NOT EXISTS chunks_tsv_gin
    ON chunks USING gin (tsv);

-- 6. B-tree index: speeds up the RBAC filter on access_role.
CREATE INDEX IF NOT EXISTS chunks_access_role_idx
    ON chunks (access_role);
