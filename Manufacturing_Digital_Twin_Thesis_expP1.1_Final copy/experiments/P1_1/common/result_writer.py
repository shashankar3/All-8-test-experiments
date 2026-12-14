

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from experiments.P1_1.common.metrics_aggregator import (
    P1MetricsAggregator,
)


class P1ResultWriter:

    def __init__(self, output_directory: str):

        self.output_directory = Path(output_directory)

        self.raw_directory = self.output_directory / "raw"
        self.replication_directory = (
            self.output_directory / "replication"
        )
        self.aggregated_directory = (
            self.output_directory / "aggregated"
        )
        self.audit_directory = self.output_directory / "audit"

        for directory in (
            self.output_directory,
            self.raw_directory,
            self.replication_directory,
            self.aggregated_directory,
            self.audit_directory,
        ):
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    # =========================================================
    # Serialization
    # =========================================================

    @staticmethod
    def _json_safe(value):
       

        if value is None:
            return None

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, str)):
            return value

        if isinstance(value, float):

            if math.isnan(value):
                return None

            if math.isinf(value):
                return None

            return value

        if isinstance(value, dict):

            return {
                str(key): P1ResultWriter._json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [
                P1ResultWriter._json_safe(item)
                for item in value
            ]

        if isinstance(value, set):
            return [
                P1ResultWriter._json_safe(item)
                for item in sorted(value, key=str)
            ]

        # NumPy scalar support.
        if hasattr(value, "item"):

            try:
                return P1ResultWriter._json_safe(
                    value.item()
                )

            except (ValueError, TypeError):
                pass

        # Fallback for unsupported objects.
        return str(value)

    @staticmethod
    def _flatten_record(
        record: Dict,
        parent_key: str = "",
        separator: str = "_",
    ) -> Dict:
        

        flattened = {}

        for key, value in record.items():

            new_key = (
                f"{parent_key}{separator}{key}"
                if parent_key
                else str(key)
            )

            if isinstance(value, dict):

                flattened.update(
                    P1ResultWriter._flatten_record(
                        value,
                        parent_key=new_key,
                        separator=separator,
                    )
                )

            elif isinstance(value, (list, tuple, set)):

                flattened[new_key] = json.dumps(
                    P1ResultWriter._json_safe(value),
                    ensure_ascii=False,
                    allow_nan=False,
                )

            else:

                flattened[new_key] = (
                    P1ResultWriter._json_safe(value)
                )

        return flattened



    @classmethod
    def _write_csv(
        cls,
        records: Iterable[Dict],
        output_path: Path,
    ) -> Path:
       

        records = list(records)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        flattened = [
            cls._flatten_record(record)
            for record in records
        ]

        fieldnames = []

        for record in flattened:

            for field in record:

                if field not in fieldnames:
                    fieldnames.append(field)

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as csv_file:

            if not fieldnames:
                return output_path

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(flattened)

        return output_path

    @classmethod
    def _write_json(
        cls,
        data,
        output_path: Path,
    ) -> Path:

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        safe_data = cls._json_safe(data)

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as json_file:

            json.dump(
                safe_data,
                json_file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        return output_path



    @staticmethod
    def extract_evaluator_records(evaluator):
      

        methods = {
            "raw": "get_raw_records",
            "state": "get_state_records",
            "duration": "get_duration_records",
            "probabilistic": "get_probabilistic_records",
            "worker": "get_worker_records",
        }

        extracted = {}

        for collection_name, method_name in methods.items():

            method = getattr(
                evaluator,
                method_name,
                None,
            )

            if callable(method):

                records = method()

            else:

                records = []

            if records is None:
                records = []

            extracted[collection_name] = [
                dict(record)
                for record in records
            ]

        return extracted



    @staticmethod
    def add_metadata(
        records: Iterable[Dict],
        metadata: Optional[Dict] = None,
    ) -> List[Dict]:
      

        metadata = dict(metadata or {})

        output = []

        for record in records:

            updated = dict(metadata)

            # Preserve the record's own values over defaults.
            updated.update(dict(record))

            extra = updated.get("extra_metadata")

            if not isinstance(extra, dict):
                extra = {}

            # Normalize scenario.
            if updated.get("scenario") is None:

                updated["scenario"] = (
                    updated.get("scenario_name")
                    or metadata.get("scenario")
                    or extra.get("scenario")
                    or extra.get("scenario_name")
                )

            # Normalize prediction approach.
            if updated.get("prediction_approach") is None:

                updated["prediction_approach"] = (
                    extra.get("prediction_approach")
                    or extra.get("approach")
                    or metadata.get("prediction_approach")
                    or metadata.get("approach")
                )

            # Normalize observation quantity.
            if updated.get("training_observations") is None:

                updated["training_observations"] = (
                    extra.get("training_observations")
                    or metadata.get("training_observations")
                )

            # Normalize replication ID if supplied in metadata.
            if updated.get("replication_id") is None:

                updated["replication_id"] = (
                    extra.get("replication_id")
                    or metadata.get("replication_id")
                )

            # Keep the original nested metadata intact.
            updated["extra_metadata"] = extra

            output.append(updated)

        return output

 

    def export_prediction_records(
        self,
        records: Iterable[Dict],
        metadata: Optional[Dict] = None,
        filename: str = "p1_1_prediction_records",
    ) -> Path:

        records = self.add_metadata(
            records,
            metadata,
        )

        csv_path = (
            self.raw_directory / f"{filename}.csv"
        )

        json_path = (
            self.raw_directory / f"{filename}.json"
        )

        self._write_csv(
            records,
            csv_path,
        )

        self._write_json(
            records,
            json_path,
        )

        return csv_path



    def export_evaluator_collections(
        self,
        evaluator_records: Dict[str, List[Dict]],
        metadata: Optional[Dict] = None,
    ) -> Dict[str, str]:

        paths = {}

        for collection_name, records in evaluator_records.items():

            records = self.add_metadata(
                records,
                metadata,
            )

            path = (
                self.raw_directory
                / f"p1_1_{collection_name}_records.csv"
            )

            self._write_csv(
                records,
                path,
            )

            paths[collection_name] = str(path)

        return paths

  

    def export_aggregated_metrics(
        self,
        aggregation_result: Dict[str, List[Dict]],
    ) -> Dict[str, str]:
       

        paths = {}

        outputs = {
            "replication": (
                "replication_results",
                self.replication_directory
                / "p1_1_replication_results.csv",
            ),

            "aggregated": (
                "aggregated_results",
                self.aggregated_directory
                / "p1_1_aggregated_results.csv",
            ),

            "paired": (
                "paired_comparisons",
                self.aggregated_directory
                / "p1_1_paired_comparisons.csv",
            ),

            "confusion": (
                "confusion_matrices",
                self.aggregated_directory
                / "p1_1_confusion_matrices.csv",
            ),
        }

        for output_name, (result_key, path) in outputs.items():

            records = aggregation_result.get(
                result_key,
                [],
            )

            self._write_csv(
                records,
                path,
            )

            paths[output_name] = str(path)

        return paths



    def export_prediction_audit(
        self,
        audit_records: Iterable[Dict],
        filename: str = "p1_1_prediction_audit",
    ) -> Path:

        records = list(audit_records)

        path = (
            self.audit_directory / f"{filename}.csv"
        )

        self._write_csv(
            records,
            path,
        )

        return path

 
    def export_evaluator(
        self,
        evaluator,
        metadata: Optional[Dict] = None,
        group_fields=None,
        confidence_level: float = 0.95,
        timing_tolerances=(1.0, 2.0, 5.0),
        expected_replications=None,
        audit_records=None,
    ) -> Dict[str, str]:
    

        evaluator_records = self.extract_evaluator_records(
            evaluator
        )

        paths = {}

        # Export the evaluator's separate collections.
        paths.update(
            self.export_evaluator_collections(
                evaluator_records,
                metadata,
            )
        )

        # Export complete raw prediction records.
        raw_records = self.add_metadata(
            evaluator_records.get("raw", []),
            metadata,
        )

        raw_path = self.export_prediction_records(
            raw_records,
            filename="p1_1_prediction_records",
        )

        paths["raw"] = str(raw_path)

        if group_fields is None:

            group_fields = (
                "scenario",
                "training_observations",
                "prediction_approach",
            )

        aggregation_result = (
            P1MetricsAggregator.aggregate_experiment(
                records=raw_records,
                group_fields=group_fields,
                replication_field="replication_id",
                confidence_level=confidence_level,
                timing_tolerances=timing_tolerances,
                expected_replications=expected_replications,
            )
        )

        paths.update(
            self.export_aggregated_metrics(
                aggregation_result
            )
        )

        if audit_records is not None:

            audit_path = self.export_prediction_audit(
                audit_records
            )

            paths["audit"] = str(audit_path)

        return paths



    def export_experiment_results(
        self,
        prediction_records,
        metadata=None,
        audit_records=None,
        expected_replications=None,
        group_fields=None,
        confidence_level=0.95,
        timing_tolerances=(1.0, 2.0, 5.0),
    ):
       

        records = self.add_metadata(
            prediction_records,
            metadata,
        )

        paths = {}

        # -----------------------------------------------------
        # Raw records
        # -----------------------------------------------------

        raw_path = self.export_prediction_records(
            records,
            filename="p1_1_prediction_records",
        )

        paths["raw"] = str(raw_path)

        # -----------------------------------------------------
        # Aggregation configuration
        # -----------------------------------------------------

        if group_fields is None:

            group_fields = (
                "scenario",
                "training_observations",
                "prediction_approach",
            )

        # -----------------------------------------------------
        # Experiment-level aggregation
        # -----------------------------------------------------

        aggregation_result = (
            P1MetricsAggregator.aggregate_experiment(
                records=records,
                group_fields=group_fields,
                replication_field="replication_id",
                confidence_level=confidence_level,
                timing_tolerances=timing_tolerances,
                expected_replications=expected_replications,
            )
        )

        paths.update(
            self.export_aggregated_metrics(
                aggregation_result
            )
        )

        # -----------------------------------------------------
        # Prediction audit
        # -----------------------------------------------------

        if audit_records is not None:

            audit_path = self.export_prediction_audit(
                audit_records
            )

            paths["audit"] = str(audit_path)

        # -----------------------------------------------------
        # Export summary manifest
        # -----------------------------------------------------

        manifest = {
            "experiment": "P1.1",
            "prediction_record_count": len(records),
            "expected_replication_count": (
                len(expected_replications)
                if expected_replications is not None
                else None
            ),
            "aggregation_group_fields": list(group_fields),
            "confidence_level": confidence_level,
            "timing_tolerances_seconds": list(
                timing_tolerances
            ),
            "output_files": paths,
        }

        manifest_path = (
            self.output_directory
            / "p1_1_export_manifest.json"
        )

        self._write_json(
            manifest,
            manifest_path,
        )

        paths["manifest"] = str(manifest_path)

        return paths
