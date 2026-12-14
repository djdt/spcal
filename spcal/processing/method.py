"""The main processing module for SPCal.
The processing method takes in an SPCalDataFile and processes it to SPCalResults."""
# Copyright 2025 Thomas Lockwood
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from spcal import particle
from spcal.cluster import (
    agglomerative_cluster,
    prepare_results_for_clustering,
)
from spcal.datafile import SPCalDataFile
from spcal.detection import accumulate_detections, combine_regions, detection_baselines
from spcal.isotope import SPCalIsotopeBase, SPCalIsotopeExpression
from spcal.processing import CALIBRATION_KEYS
from spcal.processing.filter import (
    SPCalClusterFilter,
    SPCalIndexFilter,
    SPCalResultFilter,
    SPCalValueFilter,
)
from spcal.processing.options import (
    SPCalInstrumentOptions,
    SPCalIsotopeOptions,
    SPCalLimitOptions,
    SPCalProcessingOptions,
)
from spcal.processing.result import SPCalProcessingResult

logger = logging.getLogger(__name__)


class SPCalProcessingMethod:
    """Main class for processing a `SPCalDataFile` into `SPCalProcessingResult`s.

    Attributes:
        result_filters: detection filters that take an `SPCalProcessingResult`
        index_filters: detection filters that use detection positions
        exclusion_regions: regions (start, end time in seconds) to exclude from processing
        expressions: expressions that are calculated for each datafile if valid
    """

    def __init__(
        self,
        instrument_options: SPCalInstrumentOptions | None = None,
        limit_options: SPCalLimitOptions | None = None,
        isotope_options: dict[SPCalIsotopeBase, SPCalIsotopeOptions] | None = None,
        processing_options: SPCalProcessingOptions | None = None,
    ):
        if instrument_options is None:
            instrument_options = SPCalInstrumentOptions(None, None)
        if limit_options is None:
            limit_options = SPCalLimitOptions()
        if isotope_options is None:
            isotope_options = {}
        if processing_options is None:
            processing_options = SPCalProcessingOptions()

        self.instrument_options = instrument_options
        self.limit_options = limit_options
        self.isotope_options = isotope_options
        self.processing_options = processing_options

        self.result_filters: list[list[SPCalResultFilter]] = [[]]
        self.index_filters: list[list[SPCalIndexFilter]] = [[]]
        self.exclusion_regions: list[tuple[float, float]] = []

        self.expressions: list[SPCalIsotopeExpression] = []

    def setFilters(
        self,
        result_filters: list[list["SPCalResultFilter"]],
        index_filters: list[list["SPCalIndexFilter"]],
    ):
        self.result_filters = result_filters
        self.index_filters = index_filters

    @staticmethod
    def calculate_result_for_isotope(
        method: "SPCalProcessingMethod",
        data_file: SPCalDataFile,
        isotope: SPCalIsotopeBase,
        max_size: int | None,
    ) -> SPCalProcessingResult:
        """Creates a result for the `isotope` in `data_file` using processing options in `method`.

        Args:
            method: the processing method to use
            data_file: data file to draw values from
            isotope: isotope used
            max_size: if not None, only process this number of events

        Returns:
            processed result
        """
        limit = method.limit_options.limitsForIsotope(
            data_file, isotope, method.exclusion_regions
        )

        limit_accumulation = method.processing_options.accumulationLimit(limit)
        limit_detection = limit.detection_threshold
        limit_accumulation = np.minimum(limit_accumulation, limit_detection)

        signals = data_file[isotope][:max_size]
        times = data_file.times[:max_size]

        if not np.all(np.isfinite(signals)):  # pragma: no cover
            logger.warning("non-finite signals detected")
        if not np.all(np.isfinite(times)):  # pragma: no cover
            raise ValueError("non-finite times detetected")

        # convert exclusion_regions to a mask
        mask = np.ones(signals.size, dtype=bool)
        if len(method.exclusion_regions) > 0:
            idx = np.searchsorted(data_file.times, method.exclusion_regions)
            for start, end in idx:
                mask[start:end] = False
        idx = np.searchsorted(data_file.times, data_file.exclusionRegions(isotope))
        for start, end in idx:
            mask[start:end] = False

        detections, regions = accumulate_detections(
            signals,
            limit_accumulation=limit_accumulation,
            limit_detection=limit_detection,
            points_required=method.processing_options.points_required,
            prominence_required=method.processing_options.prominence_required,
        )

        # Subtract bases
        if method.processing_options.subtract_baselines:
            bases = detection_baselines(limit.mean_signal, regions)
            detections -= bases

        if not np.all(mask):
            valid = np.logical_and.reduceat(mask, regions.flat)[::2]
            detections, regions = detections[valid], regions[valid]

        return SPCalProcessingResult(
            isotope,
            limit=limit,
            method=method,
            event_time=data_file.event_time,
            data_file_path=data_file.path,
            signals=signals,
            mask=mask,
            times=times,
            detections=detections,
            regions=regions,
        )

    def processDataFile(
        self,
        data_file: SPCalDataFile,
        isotopes: Sequence[SPCalIsotopeBase] | None = None,
        max_size: int | None = None,
    ) -> dict[SPCalIsotopeBase, SPCalProcessingResult]:
        """Calls `SPCalProcessingMethod.calculate_result_for_isotope` in a thread pool.

        Args:
            data_file: data file to draw values from
            isotopes: list of isotopes to process, or None for all isotopes
            max_size: if not None, only process this number of events

        Returns:
            list of processed results
        """
        if isotopes is None:
            isotopes = data_file.selected_isotopes

        isotopes = list(isotopes) + self.expressions

        with ThreadPoolExecutor() as exec:
            futures = [
                exec.submit(
                    SPCalProcessingMethod.calculate_result_for_isotope,
                    self,
                    data_file,
                    isotope,
                    max_size,
                )
                for isotope in isotopes
                if isotope in data_file.isotopes
                or (
                    isinstance(isotope, SPCalIsotopeExpression)
                    and isotope.validForIsotopes(data_file.isotopes)
                )
            ]
            results = {future.result().isotope: future.result() for future in futures}

        return results

    def assignPeakIndicies(
        self, results: dict[SPCalIsotopeBase, SPCalProcessingResult]
    ) -> np.ndarray:
        """Assigns shared peak indicies to results.

        Computes unique (non-overlapped) regions for all results and then assigns
        an index to each. These indicies are saved into `SPCalProcessingResult.peak_indicies`.

        Args:
            results: dict of results

        Returns:
            shared regions, shape (N, 2)
        """
        if len(results) == 0:  # pragma: no cover
            return np.empty((0, 2), dtype=int)

        # combined regions for multi-element peaks
        all_regions = combine_regions(
            [result.regions for result in results.values()], 2
        )
        for result in results.values():
            result.peak_indicies = (
                np.searchsorted(all_regions[:, 0], result.regions[:, 0], side="right")
                - 1
            )
            result.number_peak_indicies = all_regions.shape[0]

        return all_regions

    def filterResults(self, results: dict[SPCalIsotopeBase, SPCalProcessingResult]):
        """Filters results using the methods `result_filters`.

        Results must have their peak indicies assigned by `assignPeakIndicies`.

        Args:
            results: dict results, e.g., from `SPCalProcessingMethod.processDataFile`
        """
        if len(results) == 0:  # pragma: no cover
            return

        # filter results
        valid_peaks = []
        for filter_group in self.result_filters:
            group_valid = np.arange(next(iter(results.values())).number_peak_indicies)
            for filter in filter_group:
                if isinstance(filter, SPCalValueFilter):
                    if filter.isotope not in results:  # pragma: no cover
                        continue
                    if filter.preferInvalid():
                        filter_invalid = filter.invalidPeaks(results[filter.isotope])
                        group_valid = np.setdiff1d(group_valid, filter_invalid)
                    else:
                        filter_valid = filter.validPeaks(results[filter.isotope])
                        group_valid = np.intersect1d(group_valid, filter_valid)
                else:  # pragma: no cover
                    raise NotImplementedError(f"filter type {type(filter)}")

            valid_peaks = np.union1d(group_valid, valid_peaks)

        for result in results.values():
            result.filter_indicies = np.flatnonzero(
                np.isin(result.peak_indicies, valid_peaks)  # type: ignore , set above
            )

    def filterIndicies(
        self,
        results: dict[SPCalIsotopeBase, SPCalProcessingResult],
        clusters: dict[str, np.ndarray],
    ):
        """Filters results using the methods `index_filters`.

        Results must have their peak indicies assigned by `assignPeakIndicies`.

        Args:
            results: dict results, e.g., from `SPCalProcessingMethod.processDataFile`
        """
        if len(results) == 0:  # pragma: no cover
            return

        valid_peaks = []
        for filter_group in self.index_filters:
            group_valid = np.arange(next(iter(results.values())).number_peak_indicies)
            for filter in filter_group:
                if isinstance(filter, SPCalClusterFilter):
                    if filter.key not in clusters:  # pragma: no cover
                        continue
                    if filter.preferInvalid():  # pragma: no cover, not used
                        raise NotImplementedError
                        filter_invalid = filter.invalidPeaks(clusters[filter.key])
                        group_valid = np.setdiff1d(group_valid, filter_invalid)
                    else:
                        filter_valid = filter.validPeaks(clusters[filter.key])
                        group_valid = np.intersect1d(group_valid, filter_valid)
                else:  # pragma: no cover
                    raise NotImplementedError(f"filter type {type(filter)}")

            valid_peaks = np.union1d(group_valid, valid_peaks)

        for result in results.values():
            result.filter_indicies = np.flatnonzero(
                np.isin(result.peak_indicies, valid_peaks)  # type: ignore , set above
            )

    def processClusters(
        self,
        results: dict[SPCalIsotopeBase, SPCalProcessingResult],
        key: str = "signal",
    ) -> np.ndarray:
        """Perform HAC and get cluster indicies.

        Indicies are sorted by size (1 = largest).

        Args:
            results: results to cluster
            key: which calibration mode to use

        Returns:
            cluster indicies
        """
        if any(
            result.peak_indicies is None for result in results.values()
        ):  # pragma: no cover
            raise ValueError("cannot cluster, peak_indicies have not been generated")

        if len(results) == 0:  # pragma: no cover
            return np.array([], dtype=int)

        npeaks = np.amax([result.number_peak_indicies for result in results.values()])
        if npeaks == 0:  # pragma: no cover
            return np.array([], dtype=int)

        X, valid = prepare_results_for_clustering(list(results.values()), npeaks, key)
        clusters = np.zeros(npeaks, dtype=int)
        clusters[valid] = agglomerative_cluster(
            X[valid], self.processing_options.cluster_distance
        )
        return clusters

    def canCalibrate(self, key: str, isotope: SPCalIsotopeBase) -> bool:
        """Check if the method is valid for a key and isotope pair.

        Args:
            key: calibration mode
            isotope: isotope to calibrate

        Returns:
            True if the method can calibrate
        """
        if key not in CALIBRATION_KEYS:  # pragma: no cover
            raise ValueError(f"unknown calibration key '{key}'")
        if key == "signal":
            return True  # no calibration
        if isotope not in self.isotope_options:  # pragma: no cover
            logger.warning(f"cannot calibrate, {isotope} not found in isotope options")
            return False

        return self.instrument_options.canCalibrate(
            key, self.processing_options.calibration_mode
        ) and self.isotope_options[isotope].canCalibrate(
            key, self.processing_options.calibration_mode
        )

    def calibrateTo(
        self,
        signals: float | np.ndarray,
        key: str,
        isotope: SPCalIsotopeBase,
        event_time: float,
    ) -> float | np.ndarray:
        """Calibrate signals values (counts) to mass or size.

        Args:
            signals: value(s) in cts
            key: calibration mode
            isotope: isotope to calibrate
            event_time: time of a single event in seconds

        Returns:
            values calibrated to the selected SI unit
        """
        if key == "signal":
            return signals
        elif key == "mass":
            return self.calibrateToMass(signals, isotope, event_time)
        elif key == "size":
            return self.calibrateToSize(signals, isotope, event_time)
        else:  # pragma: no cover
            raise ValueError(f"unknown calibration key '{key}'")

    def calibrateToMass(
        self, signals: float | np.ndarray, isotope: SPCalIsotopeBase, event_time: float
    ) -> float | np.ndarray:
        """Convert signals into massses.

        Args:
            signals: value(s) in cts
            isotope: isotope being calibrated
            event_time: time of a signel event in seconds

        Returns:
            masses in kg
        """
        mass_fraction = self.isotope_options[isotope].mass_fraction
        assert mass_fraction is not None

        if self.processing_options.calibration_mode == "efficiency":
            assert self.instrument_options.uptake is not None
            assert self.instrument_options.efficiency is not None
            response = self.isotope_options[isotope].response
            assert response is not None

            return particle.particle_mass(
                signals,
                dwell=event_time,
                efficiency=self.instrument_options.efficiency,
                flow_rate=self.instrument_options.uptake,
                response_factor=response,
                mass_fraction=mass_fraction,
            )
        else:
            mass_response = self.isotope_options[isotope].mass_response
            assert mass_response is not None
            return signals * mass_response / mass_fraction

    def calibrateToSize(
        self, signals: float | np.ndarray, isotope: SPCalIsotopeBase, event_time: float
    ) -> float | np.ndarray:
        """Convert signals into sizes.

        Args:
            signals: value(s) in cts
            isotope: isotope being calibrated
            event_time: time of a signel event in seconds

        Returns:
            sizes in m
        """
        density = self.isotope_options[isotope].density
        assert density is not None
        return particle.particle_size(
            self.calibrateToMass(signals, isotope, event_time), density=density
        )
