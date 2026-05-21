# Requirements Document

## Introduction

This document defines the requirements for a GenAI RAG (Retrieval-Augmented Generation) MVP that enables users to explore and query Alzheimer's clinical trials. The system ingests data from ClinicalTrials.gov API, indexes it for semantic search, and provides a conversational interface for users to ask questions about the trials.

## Glossary

- **RAG_System**: The Retrieval-Augmented Generation system that combines semantic search with LLM-based response generation
- **Data_Ingestion_Service**: The component responsible for fetching clinical trial data from ClinicalTrials.gov API
- **Vector_Store**: The database that stores embedded representations of clinical trial documents for semantic search
- **Query_Engine**: The component that processes user questions, retrieves relevant trial data, and generates responses
- **Clinical_Trial**: A research study record from ClinicalTrials.gov containing study details, eligibility criteria, locations, and outcomes
- **Embedding_Service**: The component that converts text into vector representations for semantic similarity search
- **Conversation_Interface**: The user-facing component for submitting questions and receiving answers

## Requirements

### Requirement 1: Ingest Clinical Trial Data

**User Story:** As a researcher, I want the system to fetch Alzheimer's clinical trial data from ClinicalTrials.gov, so that I have access to relevant trial information.

#### Acceptance Criteria

1. WHEN the Data_Ingestion_Service is triggered, THE Data_Ingestion_Service SHALL fetch clinical trials from ClinicalTrials.gov API matching the following criteria: condition contains the configured condition (default:"Alzheimer") and study start date is within the configured year range (default: 2025-2026). Location filter is optional and can be configured.
2. WHEN a clinical trial is fetched, THE Data_Ingestion_Service SHALL extract the following fields: NCT ID, title, brief summary, detailed description, eligibility criteria, study status, start date, completion date, sponsor, intervention details, and study locations
3. WHEN the API returns paginated results, THE Data_Ingestion_Service SHALL retrieve all pages until no more results are available
4. IF the ClinicalTrials.gov API is unavailable, THEN THE Data_Ingestion_Service SHALL retry the request up to 3 times with exponential backoff
5. IF the API returns an error after all retries, THEN THE Data_Ingestion_Service SHALL log the error with timestamp and error details

### Requirement 2: Normalize and Index Clinical Trial Documents

**User Story:** As a researcher, I want clinical trial data to be normalized into LLM-friendly text and indexed for semantic search, so that I can find relevant trials based on natural language queries with high accuracy.

#### Acceptance Criteria

1. WHEN a clinical trial is ingested, THE Data_Ingestion_Service SHALL normalize the raw trial data into a clean narrative format containing: Trial ID, Title, Study Type, Phase, Recruitment Status, Age Range, Locations, Brief Summary, Detailed Description, Eligibility Criteria (Inclusion/Exclusion), Primary Outcomes, and Secondary Outcomes
2. WHEN a trial is normalized, THE Embedding_Service SHALL chunk the trial by semantic section into the following chunks: Overview chunk (title, phase, status, summary), Detailed Description chunk, Eligibility chunk (inclusion/exclusion criteria), and Outcomes chunk (primary/secondary outcomes)
3. WHEN chunks are created, THE Embedding_Service SHALL attach metadata to each chunk including: Trial ID (NCT ID), Section type (overview/eligibility/outcomes/description), Countries, Phase, and Recruitment status
4. WHEN chunks are created, THE Embedding_Service SHALL generate vector embeddings for each chunk
5. WHEN embeddings are generated, THE Vector_Store SHALL store the embeddings along with the chunk content and metadata
6. THE Vector_Store SHALL support similarity search to retrieve the top K most relevant chunks for a given query embedding
7. THE Vector_Store SHALL support metadata filtering to narrow search results by section type, city, phase, or recruitment status
8. WHEN a trial is re-ingested with updated content, THE Vector_Store SHALL update the existing chunks rather than create duplicates

### Requirement 3: Process User Queries

**User Story:** As a researcher, I want to ask natural language questions about clinical trials, so that I can quickly find relevant information without manual searching.

#### Acceptance Criteria

1. WHEN a user submits a question through the Conversation_Interface, THE Query_Engine SHALL generate an embedding for the question
2. WHEN a query embedding is generated, THE Query_Engine SHALL apply metadata filters based on query intent (e.g., eligibility questions filter to eligibility chunks, outcome questions filter to outcome chunks)
3. WHEN metadata filters are applied, THE Query_Engine SHALL retrieve the top 5 most semantically similar chunks from the Vector_Store
4. WHEN relevant chunks are retrieved, THE Query_Engine SHALL construct a prompt containing the user question and retrieved chunk context with their metadata
5. WHEN a prompt is constructed, THE Query_Engine SHALL send the prompt to the LLM and return the generated response to the user
6. THE Query_Engine SHALL include citations referencing the NCT IDs and section types of chunks used to generate the response

### Requirement 4: Provide Conversational Interface

**User Story:** As a researcher, I want a simple interface to interact with the system, so that I can easily explore clinical trial information.

#### Acceptance Criteria

1. THE Conversation_Interface SHALL accept text input for user questions
2. THE Conversation_Interface SHALL display the generated response with cited trial references
3. WHEN a response includes trial citations, THE Conversation_Interface SHALL display the NCT ID and trial title for each cited trial
4. THE Conversation_Interface SHALL display a loading indicator while the Query_Engine processes the request
5. IF the Query_Engine returns an error, THEN THE Conversation_Interface SHALL display a user-friendly error message

### Requirement 5: Handle Query Scope

**User Story:** As a researcher, I want the system to stay focused on the indexed clinical trials, so that I receive accurate and relevant responses.

#### Acceptance Criteria

1. WHEN a user asks a question unrelated to Alzheimer's clinical trials in France, THE Query_Engine SHALL respond indicating the question is outside the scope of the indexed data
2. WHEN no relevant trials are found for a query, THE Query_Engine SHALL inform the user that no matching trials were found and suggest refining the question
3. THE Query_Engine SHALL not fabricate clinical trial information that is not present in the indexed data

### Requirement 6: Support Data Refresh

**User Story:** As a system administrator, I want to refresh the clinical trial data, so that the system stays current with new trials.

#### Acceptance Criteria

1. WHEN a data refresh is triggered, THE Data_Ingestion_Service SHALL fetch the latest trials matching the filter criteria from ClinicalTrials.gov
2. WHEN new trials are found during refresh, THE Data_Ingestion_Service SHALL add them to the Vector_Store
3. WHEN existing trials have updated information, THE Data_Ingestion_Service SHALL update the corresponding entries in the Vector_Store
