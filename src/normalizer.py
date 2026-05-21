"""Data normalizer for clinical trial API responses."""

from models import NormalizedTrial


class TrialNormalizer:
    """Transforms raw ClinicalTrials.gov API responses into normalized trial structures."""

    def normalize(self, raw_trial: dict) -> NormalizedTrial:
        """Convert raw API response to normalized trial structure.
        
        Args:
            raw_trial: Raw trial data from ClinicalTrials.gov API
            
        Returns:
            NormalizedTrial with all extracted fields
        """
        protocol = raw_trial.get("protocolSection", {})
        
        # Identification module
        identification = protocol.get("identificationModule", {})
        nct_id = identification.get("nctId", "")
        title = identification.get("briefTitle", "")
        
        # Status module
        status_module = protocol.get("statusModule", {})
        recruitment_status = status_module.get("overallStatus", "")
        start_date_struct = status_module.get("startDateStruct", {})
        start_date = start_date_struct.get("date", "")
        completion_date_struct = status_module.get("completionDateStruct", {})
        completion_date = completion_date_struct.get("date") if completion_date_struct else None
        
        # Description module
        description_module = protocol.get("descriptionModule", {})
        brief_summary = description_module.get("briefSummary", "")
        detailed_description = description_module.get("detailedDescription", "")
        
        # Design module
        design_module = protocol.get("designModule", {})
        study_type = design_module.get("studyType", "")
        phases = design_module.get("phases", [])
        phase = phases[0] if phases else None
        
        # Eligibility module
        eligibility_module = protocol.get("eligibilityModule", {})
        eligibility_text = eligibility_module.get("eligibilityCriteria", "")
        inclusion_criteria, exclusion_criteria = self._extract_eligibility_criteria(eligibility_text)
        
        # Extract age range from eligibility
        min_age = eligibility_module.get("minimumAge", "")
        max_age = eligibility_module.get("maximumAge", "")
        age_range = self._format_age_range(min_age, max_age)
        
        # Outcomes module
        outcomes_module = protocol.get("outcomesModule", {})
        primary_outcomes = self._extract_outcomes(outcomes_module.get("primaryOutcomes", []))
        secondary_outcomes = self._extract_outcomes(outcomes_module.get("secondaryOutcomes", []))
        
        # Contacts and locations module
        contacts_locations = protocol.get("contactsLocationsModule", {})
        locations = self._extract_locations(contacts_locations.get("locations", []))
        
        # Sponsor module
        sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
        lead_sponsor = sponsor_module.get("leadSponsor", {})
        sponsor = lead_sponsor.get("name", "")
        
        # Arms and interventions module
        arms_interventions = protocol.get("armsInterventionsModule", {})
        interventions = self._extract_interventions(arms_interventions.get("interventions", []))
        
        return NormalizedTrial(
            nct_id=nct_id,
            title=title,
            study_type=study_type,
            phase=phase,
            recruitment_status=recruitment_status,
            age_range=age_range,
            locations=locations,
            brief_summary=brief_summary,
            detailed_description=detailed_description,
            inclusion_criteria=inclusion_criteria,
            exclusion_criteria=exclusion_criteria,
            primary_outcomes=primary_outcomes,
            secondary_outcomes=secondary_outcomes,
            sponsor=sponsor,
            start_date=start_date,
            completion_date=completion_date,
            interventions=interventions,
        )

    def _extract_eligibility_criteria(self, criteria_text: str) -> tuple[list[str], list[str]]:
        """Parse eligibility text into inclusion and exclusion lists.
        
        Args:
            criteria_text: Raw eligibility criteria text from API
            
        Returns:
            Tuple of (inclusion_criteria, exclusion_criteria) lists
        """
        if not criteria_text:
            return [], []
        
        inclusion_criteria: list[str] = []
        exclusion_criteria: list[str] = []
        
        # Normalize line endings and split into lines
        text = criteria_text.replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")
        
        current_section = None
        current_criterion = []
        
        for line in lines:
            stripped = line.strip()
            lower_stripped = stripped.lower()
            
            # Check for section headers
            if "inclusion criteria" in lower_stripped:
                # Save any pending criterion
                if current_criterion and current_section:
                    criterion_text = " ".join(current_criterion).strip()
                    if criterion_text:
                        if current_section == "inclusion":
                            inclusion_criteria.append(criterion_text)
                        else:
                            exclusion_criteria.append(criterion_text)
                current_criterion = []
                current_section = "inclusion"
                continue
            elif "exclusion criteria" in lower_stripped:
                # Save any pending criterion
                if current_criterion and current_section:
                    criterion_text = " ".join(current_criterion).strip()
                    if criterion_text:
                        if current_section == "inclusion":
                            inclusion_criteria.append(criterion_text)
                        else:
                            exclusion_criteria.append(criterion_text)
                current_criterion = []
                current_section = "exclusion"
                continue
            
            if current_section is None:
                continue
            
            # Skip empty lines
            if not stripped:
                # Save any pending criterion on empty line
                if current_criterion:
                    criterion_text = " ".join(current_criterion).strip()
                    if criterion_text:
                        if current_section == "inclusion":
                            inclusion_criteria.append(criterion_text)
                        else:
                            exclusion_criteria.append(criterion_text)
                    current_criterion = []
                continue
            
            # Check if this is a new list item (starts with -, *, •, or number)
            is_list_item = (
                stripped.startswith("-") or
                stripped.startswith("*") or
                stripped.startswith("•") or
                (len(stripped) > 1 and stripped[0].isdigit() and stripped[1] in ".)")
            )
            
            if is_list_item:
                # Save any pending criterion
                if current_criterion:
                    criterion_text = " ".join(current_criterion).strip()
                    if criterion_text:
                        if current_section == "inclusion":
                            inclusion_criteria.append(criterion_text)
                        else:
                            exclusion_criteria.append(criterion_text)
                    current_criterion = []
                
                # Remove the list marker and add to current criterion
                cleaned = stripped.lstrip("-*•").strip()
                # Also handle numbered items
                if cleaned and cleaned[0].isdigit():
                    # Remove number and following . or )
                    idx = 0
                    while idx < len(cleaned) and cleaned[idx].isdigit():
                        idx += 1
                    if idx < len(cleaned) and cleaned[idx] in ".)":
                        cleaned = cleaned[idx + 1:].strip()
                if cleaned:
                    current_criterion.append(cleaned)
            else:
                # Continuation of previous criterion
                if current_criterion:
                    current_criterion.append(stripped)
                elif stripped:
                    # Start a new criterion if we have text but no list marker
                    current_criterion.append(stripped)
        
        # Don't forget the last criterion
        if current_criterion and current_section:
            criterion_text = " ".join(current_criterion).strip()
            if criterion_text:
                if current_section == "inclusion":
                    inclusion_criteria.append(criterion_text)
                else:
                    exclusion_criteria.append(criterion_text)
        
        return inclusion_criteria, exclusion_criteria

    def _extract_locations(self, locations: list[dict]) -> list[str]:
        """Extract location strings from location objects.
        
        Args:
            locations: List of location dictionaries from API
            
        Returns:
            List of formatted location strings
        """
        result = []
        for loc in locations:
            parts = []
            
            facility = loc.get("facility")
            if facility:
                parts.append(facility)
            
            city = loc.get("city")
            if city:
                parts.append(city)
            
            state = loc.get("state")
            if state:
                parts.append(state)
            
            country = loc.get("country")
            if country:
                parts.append(country)
            
            if parts:
                result.append(", ".join(parts))
        
        return result

    def _format_age_range(self, min_age: str, max_age: str) -> str:
        """Format age range from min and max age strings.
        
        Args:
            min_age: Minimum age string (e.g., "18 Years")
            max_age: Maximum age string (e.g., "65 Years")
            
        Returns:
            Formatted age range string
        """
        if min_age and max_age:
            return f"{min_age} to {max_age}"
        elif min_age:
            return f"{min_age} and older"
        elif max_age:
            return f"Up to {max_age}"
        else:
            return "Not specified"

    def _extract_outcomes(self, outcomes: list[dict]) -> list[str]:
        """Extract outcome measure descriptions.
        
        Args:
            outcomes: List of outcome dictionaries from API
            
        Returns:
            List of outcome measure strings
        """
        result = []
        for outcome in outcomes:
            measure = outcome.get("measure", "")
            if measure:
                description = outcome.get("description", "")
                time_frame = outcome.get("timeFrame", "")
                
                outcome_text = measure
                if description:
                    outcome_text += f": {description}"
                if time_frame:
                    outcome_text += f" (Time frame: {time_frame})"
                
                result.append(outcome_text)
        
        return result

    def _extract_interventions(self, interventions: list[dict]) -> list[str]:
        """Extract intervention details.
        
        Args:
            interventions: List of intervention dictionaries from API
            
        Returns:
            List of intervention description strings
        """
        result = []
        for intervention in interventions:
            intervention_type = intervention.get("type", "")
            name = intervention.get("name", "")
            description = intervention.get("description", "")
            
            if name:
                parts = []
                if intervention_type:
                    parts.append(f"[{intervention_type}]")
                parts.append(name)
                if description:
                    parts.append(f"- {description}")
                
                result.append(" ".join(parts))
        
        return result
