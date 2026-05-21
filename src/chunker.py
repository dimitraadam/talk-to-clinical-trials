"""Semantic chunker for splitting clinical trials into meaningful sections."""

from models import NormalizedTrial, TrialChunk


class SemanticChunker:
    """Splits normalized trials into semantic chunks with metadata."""

    def chunk_trial(self, trial: NormalizedTrial) -> list[TrialChunk]:
        """Split trial into 4 semantic chunks by section.
        
        Args:
            trial: A normalized clinical trial.
            
        Returns:
            List of 4 TrialChunk objects: overview, description, eligibility, outcomes.
        """
        return [
            self._create_overview_chunk(trial),
            self._create_description_chunk(trial),
            self._create_eligibility_chunk(trial),
            self._create_outcomes_chunk(trial),
        ]

    def _create_overview_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create overview chunk with title, phase, status, summary.
        
        Args:
            trial: A normalized clinical trial.
            
        Returns:
            TrialChunk containing overview information.
        """
        content_parts = [
            f"Trial: {trial.nct_id}",
            f"Title: {trial.title}",
            f"Phase: {trial.phase or 'Not specified'}",
            f"Status: {trial.recruitment_status}",
            f"Study Type: {trial.study_type}",
            f"Sponsor: {trial.sponsor}",
            f"Start Date: {trial.start_date}",
        ]
        
        if trial.completion_date:
            content_parts.append(f"Completion Date: {trial.completion_date}")
        
        content_parts.append(f"\nBrief Summary:\n{trial.brief_summary}")
        
        content = "\n".join(content_parts)
        
        return TrialChunk(
            chunk_id=f"{trial.nct_id}_overview",
            nct_id=trial.nct_id,
            section_type="overview",
            content=content,
            metadata=self._build_metadata(trial, "overview"),
        )

    def _create_description_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create detailed description chunk.
        
        Args:
            trial: A normalized clinical trial.
            
        Returns:
            TrialChunk containing detailed description.
        """
        content_parts = [
            f"Trial: {trial.nct_id}",
            f"Title: {trial.title}",
            "\nDetailed Description:",
            trial.detailed_description or "No detailed description available.",
        ]
        
        if trial.interventions:
            content_parts.append("\nInterventions:")
            for intervention in trial.interventions:
                content_parts.append(f"- {intervention}")
        
        content = "\n".join(content_parts)
        
        return TrialChunk(
            chunk_id=f"{trial.nct_id}_description",
            nct_id=trial.nct_id,
            section_type="description",
            content=content,
            metadata=self._build_metadata(trial, "description"),
        )

    def _create_eligibility_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create eligibility criteria chunk with inclusion/exclusion criteria.
        
        Args:
            trial: A normalized clinical trial.
            
        Returns:
            TrialChunk containing eligibility criteria.
        """
        content_parts = [
            f"Trial: {trial.nct_id}",
            f"Title: {trial.title}",
            f"Age Range: {trial.age_range}",
            "\nInclusion Criteria:",
        ]
        
        if trial.inclusion_criteria:
            for criterion in trial.inclusion_criteria:
                content_parts.append(f"- {criterion}")
        else:
            content_parts.append("- No inclusion criteria specified.")
        
        content_parts.append("\nExclusion Criteria:")
        
        if trial.exclusion_criteria:
            for criterion in trial.exclusion_criteria:
                content_parts.append(f"- {criterion}")
        else:
            content_parts.append("- No exclusion criteria specified.")
        
        content = "\n".join(content_parts)
        
        return TrialChunk(
            chunk_id=f"{trial.nct_id}_eligibility",
            nct_id=trial.nct_id,
            section_type="eligibility",
            content=content,
            metadata=self._build_metadata(trial, "eligibility"),
        )

    def _create_outcomes_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create outcomes chunk with primary and secondary outcomes.
        
        Args:
            trial: A normalized clinical trial.
            
        Returns:
            TrialChunk containing outcomes information.
        """
        content_parts = [
            f"Trial: {trial.nct_id}",
            f"Title: {trial.title}",
            "\nPrimary Outcomes:",
        ]
        
        if trial.primary_outcomes:
            for outcome in trial.primary_outcomes:
                content_parts.append(f"- {outcome}")
        else:
            content_parts.append("- No primary outcomes specified.")
        
        content_parts.append("\nSecondary Outcomes:")
        
        if trial.secondary_outcomes:
            for outcome in trial.secondary_outcomes:
                content_parts.append(f"- {outcome}")
        else:
            content_parts.append("- No secondary outcomes specified.")
        
        content = "\n".join(content_parts)
        
        return TrialChunk(
            chunk_id=f"{trial.nct_id}_outcomes",
            nct_id=trial.nct_id,
            section_type="outcomes",
            content=content,
            metadata=self._build_metadata(trial, "outcomes"),
        )

    def _build_metadata(self, trial: NormalizedTrial, section_type: str) -> dict:
        """Build metadata dictionary for a chunk.
        
        Args:
            trial: A normalized clinical trial.
            section_type: The type of section (overview, description, eligibility, outcomes).
            
        Returns:
            Dictionary containing chunk metadata.
        """
        countries = self._extract_countries(trial.locations)
        
        metadata = {
            "nct_id": trial.nct_id,
            "section_type": section_type,
            "phase": trial.phase or "Not specified",
            "status": trial.recruitment_status,
        }
        
        # ChromaDB doesn't allow empty lists - only add countries if non-empty
        if countries:
            metadata["countries"] = countries
        else:
            metadata["countries_str"] = "Not specified"
        
        return metadata

    def _extract_countries(self, locations: list[str]) -> list[str]:
        """Extract unique countries from location strings.
        
        Location strings are typically in format "Hospital, City, Country".
        
        Args:
            locations: List of location strings.
            
        Returns:
            List of unique country names.
        """
        countries = set()
        
        for location in locations:
            # Split by comma and take the last part as country
            parts = [part.strip() for part in location.split(",")]
            if parts:
                # The country is typically the last element
                country = parts[-1]
                if country:
                    countries.add(country)
        
        return sorted(countries)
