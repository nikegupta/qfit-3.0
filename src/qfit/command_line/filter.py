"""
filter.py - selects each spatial cluster's representative conformer by RSCC
(real-space correlation coefficient) against a single event map, instead of
raw MSE.

Why: an earlier version of this script's per-conformer selection score was
mse = np.mean((model_density - target_density) ** 2), computed directly on
the model density generated at a fixed B-factor (20) and the experimental
event map's own (arbitrary, per-map) amplitude scale, with no fitted
scale/offset between the two. In practice the model density's absolute
magnitude can be several times the target map's, and that mismatch - not
genuine shape/fit disagreement - can dominate the squared-error term. This
lets a conformer whose incidental density amplitude happens to sit closer
to the map's scale win over one that is a genuinely better shape match
(higher correlation, i.e. higher RSCC) against the same density. See mac1
x4250, cluster 2: its MSE-selected representative (model 47/48) has
RSCC=0.560, while a different sampled conformer in the very same cluster
(model 169) has RSCC=0.680 and a lower (better) MSE only after an
after-the-fact best-fit scale/offset is applied - i.e. raw MSE ranked the
worse-fitting conformer higher.

A later attempt fixed that scale mismatch by fitting a global affine
correction (MapScaler, scaling each event map onto the apo structure's own
calculated-density scale) before scoring with MSE. That made things much
worse in practice (mac1 filter_4: matched reference ligands dropped from
~780-886 to 120 out of 1215, and empty cluster_reps.csv jumped from
~200/1013 datasets to 859/1013) - PanDDA BDC event maps are sparse,
background-subtracted difference maps that carry real signal almost
exclusively at the ligand binding site and are near-zero/noise everywhere
else in the protein, so fitting one global scale/offset against the whole
apo structure is dominated by noise far from the binding site and produces
an unstable, dataset-dependent correction (sampled S ranged ~0.88-5.3, k
~0.85-1.06 across datasets) whose additive offset term can flip which
candidate conformer has the lower MSE, in either direction, independent of
which one is the genuinely better fit.

RSCC (a Pearson correlation coefficient between model and target density)
is scale- and offset-invariant by construction, so it doesn't have either
failure mode, and needs no map-scaling step at all.

Scope of the change: the per-conformer selection score (_convertAndScoreLigand,
used by _selectClusterRepresentative and the top-N cut in run()) is computed
against only the *first* event map - a deliberate computational trade-off,
since different event maps for the same dataset correlate very highly with
each other for RSCC-ranking purposes, and this score is computed for every
sampled conformer (hundreds per placer_file). The already-selected cluster
representatives are then still rescored against *every* event map by
_calcRSCCofClusters (taking the best), since that result feeds downstream
filtering (RSCC cutoff, halogen/sulfonyl overfit checks, clash
resolution) where checking every map matters more and there are only a
handful of representatives left to score.

Output files/columns (scores.csv, top_scores.csv, cluster_reps.csv,
all_cluster_reps.csv, cluster_members.csv) keep the literal 'mse' column
header even though it holds a first-event-map RSCC value rather than an
MSE - despot_filter.py reads that column by name
(CLUSTER_REPS_ORIGINAL_COLUMNS) and still treats it as a cost to minimize
via its own Pareto-front logic. That mismatch is real but out of scope
here; build_final_model.py and despot_filter.py keep their own separate,
still-MSE-based scoring for now and will be addressed separately.
"""
import argparse
import glob
from pathlib import Path
import time
import numpy as np
import heapq
import tempfile
import os
import sys
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
 

from qfit import Structure
from qfit import XMap
from qfit.xtal.transformer import get_transformer

import iotbx.pdb


class _Tee:
    """
    Minimal write-to-multiple-streams helper. Assigning sys.stdout to a _Tee lets
    every existing print() call in this module keep printing to the console as
    normal while also mirroring the same output to a log file, without having
    to touch each individual print() call.
    """
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument(
        'dataset',
        type=Path,
        help='Path to pandas dataset')
    p.add_argument(
        'placer_files',
        type=str,
        help='Glob pattern for all placer files'
    )
    p.add_argument(
        'fit_ligand_files',
        type=str,
        help='Glob pattern for all fit_ligand files'
    )
    p.add_argument(
        'output_folder',
        type=str,
        help='name of the output folder.'
    )
    p.add_argument(
        "-r",
        "--resolution",
        default=None,
        metavar="<float>",
        type=float,
        help="Map resolution (Å) (only use when providing CCP4 map files)",
    )
    p.add_argument(
        "-n",
        "--filter_proportion",
        default=1,
        metavar="<float>",
        type=float,
        help="Proportion (0-1) of the total number of input conformers "
             "(summed across all placer_files) to filter down to. "
             "e.g. 0.25 keeps the best 25%% of all input conformers; 1 keeps "
             "all of them (the top-N cut is effectively disabled). Note that "
             "a value of 0 does NOT disable this filter - max(1, round(0)) "
             "still keeps exactly 1 conformer, which is the most aggressive "
             "possible cut, not the least. (default: 1)",
    )
    p.add_argument(
        "--min_cluster_proportion",
        default=0.01,
        metavar="<float>",
        type=float,
        help="Count filtering: minimum number of member conformers a spatial "
             "cluster must have to be kept, expressed as a proportion of the "
             "number of conformers in a single placer_file's coor_set "
             "(assumed to be the same for every placer_file). e.g. with 100 "
             "conformers per placer_file, 0.1 means a cluster needs more "
             "than 10 members to be accepted; 0 disables this filter (every "
             "cluster with at least 1 member passes). Runs before RSCC "
             "filtering; clusters below this are treated as noise and "
             "discarded. (default: 0.01, i.e. more than 1 member per 100)",
    )
    p.add_argument(
        "--clash_vdw_scale",
        default=0.75,
        metavar="<float>",
        type=float,
        help="Clash detection: two cluster-representative ligand conformers "
             "are considered clashing if any pair of atoms (one from each) "
             "is closer than clash_vdw_scale * (vdw_radius_i + vdw_radius_j), "
             "using each atom's built-in qfit Structure vdw radius. Whenever "
             "two reps clash, the one with the lower RSCC is discarded. "
             "(default: 0.75)",
    )
    p.add_argument(
        "-c",
        "--rscc_cutoff",
        default=0.6,
        metavar="<float>",
        type=float,
        help="RSCC filtering: minimum real-space correlation coefficient a "
             "cluster representative's ligand must have against its best "
             "event map to be kept. Runs after count filtering and before "
             "per-placer_file de-duplication. (default: 0.6)",
    )
    p.add_argument(
        "--clustering_mode",
        default="centroid",
        choices=["all-atom", "centroid"],
        help="Distance metric used for spatial clustering of ligand "
             "conformers. 'all-atom' (default) clusters on the per-atom RMSD "
             "between two conformers' full ligand geometry. 'centroid' "
             "instead clusters on the distance between each conformer's "
             "single ligand centroid (the mean position of its atoms), which "
             "groups conformers by where the ligand sits rather than by its "
             "full pose.",
    )
    p.add_argument(
        "--clustering_cutoff",
        default=2.0,
        metavar="<float>",
        type=float,
        help="Distance cutoff (Å) used to cut the hierarchical clustering "
             "tree: two conformers end up in the same spatial cluster if the "
             "distance at which their branches merge is <= this value. "
             "Interpreted as an all-atom RMSD or a centroid-centroid "
             "distance depending on --clustering_mode. (default: 4.0)",
    )
    p.add_argument(
        "--halogen_rscc_floor",
        default=0.3,
        metavar="<float>",
        type=float,
        help="Halogen RSCC filtering: for a cluster rep whose ligand contains "
             "a Br or I atom, the RSCC is recomputed with that atom (every "
             "Br/I atom, if more than one) excluded, against the same event "
             "map that gave the rep's full-ligand RSCC. If that halogen-less "
             "RSCC falls below this value, the rep is rejected - a low value "
             "means the full-ligand RSCC was being propped up by the "
             "halogen's disproportionately strong density signal rather than "
             "a good fit of the rest of the ligand. Runs after RSCC filtering "
             "and before per-placer_file de-duplication. (default: 0.3)",
    )
    p.add_argument(
        "--ligand_cif",
        nargs="+",
        default=None,
        metavar="<cif>",
        help="Restraint dictionary cif(s) for this dataset's ligand (one per "
             "stereoisomer/variant directory under LIG_PDB_DIR). Used only to "
             "name the sulfonyl atoms for --sulfonyl_rscc_floor, from each "
             "cif's _chem_comp_bond list; every cif must name the same atoms. "
             "If omitted, sulfonyl RSCC filtering is skipped.",
    )
    p.add_argument(
        "--sulfonyl_rscc_floor",
        default=0.3,
        metavar="<float>",
        type=float,
        help="Sulfonyl RSCC filtering: for a cluster rep whose ligand contains "
             "an S(=O)(=O) group (an S with two O neighbours bonded to nothing "
             "else, per --ligand_cif), the RSCC is recomputed with that "
             "sulfonyl S and every heavy atom directly bonded to it (its two "
             "O atoms plus its C/N/O substituents; every such group, if more "
             "than one) excluded, "
             "against the same event map that gave the rep's full-ligand RSCC. "
             "If that sulfonyl-less RSCC falls below this value, the rep is "
             "rejected - same reasoning as --halogen_rscc_floor, for the "
             "sulfonyl group's strong density signal. Runs after halogen RSCC "
             "filtering and before per-placer_file de-duplication. Needs "
             "--ligand_cif. (default: 0.3)",
    )
    return p


def _cif_bonds(path):
    """
    (atom_id_1, atom_id_2) pairs from the _chem_comp_bond loop of a restraint
    dictionary cif (eLBOW/monomer-library layout), columns located by their
    header position.
    """
    cols = []
    bonds = []
    in_loop = False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith('_chem_comp_bond.'):
                in_loop = True
                cols.append(s.split('.', 1)[1].split()[0])
                continue
            if not in_loop:
                continue
            if not s or s.startswith(('loop_', '_', '#', 'data_')):
                if bonds:
                    break
                continue
            fields = s.split()
            bonds.append((fields[cols.index('atom_id_1')], fields[cols.index('atom_id_2')]))
    if not bonds:
        raise ValueError(f'no _chem_comp_bond entries found in {path}')
    return bonds


def _cif_atom_elements(path):
    """atom_id -> element symbol (upper case) from the _chem_comp_atom loop."""
    cols = []
    elements = {}
    in_loop = False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith('_chem_comp_atom.'):
                in_loop = True
                cols.append(s.split('.', 1)[1].split()[0])
                continue
            if not in_loop:
                continue
            if not s or s.startswith(('loop_', '_', '#', 'data_')):
                if elements:
                    break
                continue
            fields = s.split()
            elements[fields[cols.index('atom_id')]] = fields[cols.index('type_symbol')].upper()
    if not elements:
        raise ValueError(f'no _chem_comp_atom entries found in {path}')
    return elements


def sulfonyl_atom_names(cif_paths):
    """
    Atom names of every sulfonyl sulfur and its directly bonded heavy atoms
    in a ligand, from its restraint dictionary cif(s). A sulfonyl S is an S
    bonded to at least two O atoms whose only non-H neighbour is that S; the
    S is returned together with every non-H atom bonded to it (the two =O
    plus the C/N/O substituents). Any other S (thioether, thiophene, ...) is
    ignored. Topology only (not bond-order labels), so it holds
    however the cif typed the S-O bonds. Every cif in cif_paths (one per
    stereoisomer/variant of the same ligand) must give the same set - the
    names are then looked up in the PLACER ligand, whichever variant it came
    from. Returns a frozenset (empty if the ligand has no such group).
    """
    result = None
    for path in cif_paths:
        elements = _cif_atom_elements(path)
        neighbours = {}
        for a, b in _cif_bonds(path):
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

        def heavy_neighbours(atom):
            return [n for n in neighbours.get(atom, []) if elements.get(n) not in ('H', 'D')]

        names = set()
        for atom, element in elements.items():
            if element != 'S':
                continue
            terminal_o = [n for n in heavy_neighbours(atom)
                          if elements.get(n) == 'O' and heavy_neighbours(n) == [atom]]
            if len(terminal_o) >= 2:
                names.update([atom, *heavy_neighbours(atom)])
        names = frozenset(names)

        if result is None:
            result = names
        elif names != result:
            raise ValueError(f'sulfonyl atoms differ between ligand cifs: {sorted(result)} '
                             f'vs {sorted(names)} ({path})')
    return result if result is not None else frozenset()

class Filter():
    def __init__(self, dataset_dir, placer_files, fit_ligand_files, output_folder,
                 resolution, filter_proportion=1, min_cluster_proportion=0.01,
                 clash_vdw_scale=0.75, rscc_cutoff=0.6,
                 clustering_mode='all-atom', clustering_cutoff=4.0,
                 halogen_rscc_floor=0.3, ligand_cifs=None, sulfonyl_rscc_floor=0.3):
        self.dir = dataset_dir
        self.placer_files = placer_files
        self.fit_ligand_files = fit_ligand_files
        self.output_folder = output_folder
        self.resolution = resolution

        self._rmask = 0.5 + self.resolution / 3.0 #from qfit

        # Proportion of total input conformers (across all placer_files) to
        # keep for the top-N step. The actual integer count (self.n) can't be
        # computed until we know how many conformers there are in total, so
        # it's set in run() once self.coor_sets has been built for every
        # placer_file.
        self.filter_proportion = filter_proportion
        self.n = None

        # Count filtering: minimum number of conformers required to support a
        # spatial cluster for it to be kept, expressed as a proportion of the
        # number of conformers in a single placer_file's coor_set (assumed to
        # be the same for every placer_file). Runs before RSCC filtering.
        self.min_cluster_proportion = min_cluster_proportion

        # Clash detection: a ligand/protein atom pair clashes if their
        # distance is less than clash_vdw_scale * (sum of their vdw radii).
        self.clash_vdw_scale = clash_vdw_scale

        # RSCC filtering: minimum real-space correlation coefficient a
        # cluster representative's ligand must have against its best event
        # map to be kept.
        self.rscc_cutoff = rscc_cutoff

        # Distance metric used for spatial clustering (_spatialClustering):
        # 'all-atom' clusters on full per-atom ligand RMSD; 'centroid'
        # clusters on the distance between each conformer's single ligand
        # centroid instead.
        self.clustering_mode = clustering_mode

        # Distance cutoff (Å) used to cut the hierarchical clustering tree,
        # interpreted as an all-atom RMSD or a centroid distance depending on
        # self.clustering_mode.
        self.clustering_cutoff = clustering_cutoff

        # Halogen RSCC filtering (_filterHalogenOverfit): a Br/I atom's
        # disproportionately strong density signal can make a cluster rep's
        # full-ligand RSCC look good even when the rest of the ligand fits
        # poorly. A rep is rejected if its RSCC, recomputed with its Br/I
        # atom(s) excluded against the same event map, falls below this.
        self.halogen_rscc_floor = halogen_rscc_floor

        # Sulfonyl RSCC filtering (_filterSulfonylOverfit): same idea as the
        # halogen filter, for the sulfonyl group's strong density. The S and
        # its bonded heavy atoms are named once here from the ligand's restraint dictionary
        # cif(s) (sulfonyl_atom_names) and matched by name in each rep's
        # ligand. No cifs given -> the filter is skipped (empty name set).
        self.sulfonyl_rscc_floor = sulfonyl_rscc_floor
        self.ligand_cifs = ligand_cifs
        self.sulfonyl_atom_names = sulfonyl_atom_names(ligand_cifs) if ligand_cifs else frozenset()

        self._load_event_maps()

        # print(self.__dict__)

    def _load_event_maps(self):
        self.event_maps = {}
        self.event_maps_models = {}
        event_map_files = sorted(self.dir.glob('*-event_*_*-BDC_*_map.native.ccp4'))
        for event_file in event_map_files:
            # Use full filename as key
            event_name = str(event_file).split('/')[-1]  # e.g., "x01325-1-event_1_1-BDC_0.3_map.native.ccp4"
            self.event_maps[event_name] = XMap.fromfile(str(event_file), resolution=self.resolution)

            # make copies for density steps
            event_map_model = self.event_maps[event_name].zeros_like(self.event_maps[event_name])
            event_map_model.set_space_group("P1")
            self.event_maps_models[event_name] = event_map_model

    def run(self):
        """
        All print() output produced during this method is mirrored to
        output_folder/log.txt in addition to the console.
        """
        # Resolve and create the output folder up front (rather than partway
        # through, as before) so log.txt can capture everything from the very
        # first print() onward, including the per-placer_file progress prints
        # in the main loop below.
        output_folder = str(self.dir) + '/' + self.output_folder
        os.makedirs(output_folder, exist_ok=True)
        log_path = output_folder + '/log.txt'
        log_file = open(log_path, 'w')
        original_stdout = sys.stdout
        sys.stdout = _Tee(original_stdout, log_file)

        try:
            self.binding_site_residues = {}
            self.base_binding_sites = {}
            self.coor_sets = {}
            self.scores = {}
            self.all_scores = {}

            #main loop over placer structures
            for placer_file, fit_ligand_file in zip(self.placer_files, self.fit_ligand_files):
                print(placer_file)
                models = Structure.fromfile(placer_file).split_models()
                self.base_structure = Structure.fromfile(fit_ligand_file)

                #remove hydrogens from base structure
                self.base_structure = self.base_structure.extract("e", "H", "!=")

                # extract() only masks atoms - it doesn't touch _pdb_hierarchy, which
                # code elsewhere in this class (only_atom_group(), the ref_lig_atom_names
                # scan in _getBindingSiteConformers) walks directly, bypassing the mask.
                # Rebuild the hierarchy now so it actually reflects the H-stripped atom
                # set, keeping every downstream direct-hierarchy read in sync with it.
                self.base_structure = self.base_structure.get_selected_structure(None)

                # collapse real alternate conformations (non-blank altlocs) down
                # to a single conformer per residue - see _collapse_altlocs
                self.base_structure = self._collapse_altlocs(self.base_structure)

                #get set of binding site coors
                self.binding_site_residues.update({placer_file: self._determineBindingSite(models)})
                self.base_binding_sites.update({placer_file: self._getBaseBindingSite(placer_file)})
                self.coor_sets.update({placer_file: self._getBindingSiteConformers(models, placer_file)})

                #convert to density and score against the first event map only (RSCC)
                self.scores.update({placer_file: self._convertAndScoreLigand(placer_file)})

                # #look at all event map scores
                # self.all_scores.update({placer_file: self._convertAndScoreLigandAllEvents(placer_file)})

            #now that every placer_file's conformers have been built, figure out
            #how many models "top N" should actually be, as a proportion of the
            #total number of input conformers across all placer files
            total_conformers = sum(len(self.coor_sets[pf]) for pf in self.coor_sets)
            self.n = max(1, int(round(total_conformers * self.filter_proportion)))
            print(f'total input conformers across all placer_files: {total_conformers}')
            print(f'filtering down to top {self.n} models ({self.filter_proportion:.1%} of total)')

            #get top N by RSCC (highest first) - note this is nlargest, not
            #nsmallest, since a higher RSCC is a better fit
            top_n = heapq.nlargest(self.n,((val, key, idx) for key, lst in self.scores.items() for idx, val in enumerate(lst)))

            #write output files
            output_csv = output_folder + '/scores.csv'
            output_summary = output_folder + '/top_scores.csv'

            # output_event_csv = output_folder + '/event_map_scores.csv'
            # with open(output_event_csv, 'w+') as f:
            #     f.write('eventmap,placer_file,index,mse')
            #     f.write('\n')
            #     for placer_file in list(self.all_scores.keys()):
            #         for event_map in list(self.all_scores[placer_file].keys()):
            #             for i,score in enumerate(self.all_scores[placer_file][event_map]):
            #                 f.write(f'{event_map},{placer_file},{i},{score}')
            #                 f.write('\n')

            #write outputcsv - column kept as 'mse' for schema compatibility
            #with downstream consumers (e.g. despot_filter.py's
            #CLUSTER_REPS_ORIGINAL_COLUMNS); the value itself is now the
            #first-event-map RSCC, not an MSE. See module docstring.
            with open(output_csv, 'w+') as f:
                f.write('placer_file,index,mse')
                f.write('\n')
                for placer_file in self.placer_files:
                    for i,score in enumerate(self.scores[placer_file]):
                        f.write(f'{placer_file},{i},{score}')
                        f.write('\n')

            #write top-N score csv
            with open(output_summary, 'w+') as f:
                f.write('placer_file,index,mse')
                f.write('\n')
                for entry in top_n:
                    # print(entry)
                    score = entry[0]
                    placer_file = entry[1]
                    index = entry[2]

                    f.write(f'{placer_file},{index},{score}')
                    f.write('\n')

            #now write out spatially clustered models
            self._spatialClustering(top_n)
            self._calcRSCCofClusters()

            print(f'number of reps before filtering: {len(self.cluster_reps)}')

            # snapshot the full, unfiltered set of cluster reps and their rsccs
            # before the RSCC cutoff or per-placer_file de-duplication below
            # mutate self.cluster_reps, so the full candidate set stays inspectable
            all_cluster_reps_csv = output_folder + '/all_cluster_reps.csv'
            self._write_cluster_reps_csv(self.cluster_reps, self.cluster_rsccs, all_cluster_reps_csv)
            print(f'all (unfiltered) cluster reps written to {all_cluster_reps_csv}')

            #snapshot the unfiltered cluster reps/rsccs - covering every raw
            #cluster produced by _spatialClustering - so we can later work out,
            #for each cluster, exactly why it either did or didn't make it into
            #the final filtered set
            unfiltered_cluster_reps = dict(self.cluster_reps)
            unfiltered_cluster_rsccs = dict(self.cluster_rsccs)

            #count filtering: drop clusters that are only supported by a
            #small number of conformers, relative to the number of
            #conformers in a single placer_file's coor_set (assumed to be
            #the same for every placer_file). e.g. with
            #min_cluster_proportion 0.1 and 100 conformers per
            #placer_file, a cluster needs more than 0.1 * 100 = 10 members
            #to survive; smaller clusters are treated as noise. 0 disables
            #this filter (every cluster with at least 1 member passes). This
            #runs before the RSCC filter.
            # self.coor_sets is empty whenever the placer_files glob matched
            # nothing at all (zip() with an empty placer_files list means the
            # main loop above never ran) - next()'s default avoids a
            # StopIteration in that case; self.cluster_reps is already empty
            # too by this point, so the count-filter loop below is a no-op
            # regardless of what n_per_placer_file ends up being.
            n_per_placer_file = len(next(iter(self.coor_sets.values()), []))

            filtered_cluster_reps = {}
            for cluster_id in self.cluster_reps:
                num_cluster_members = self.cluster_reps[cluster_id][4]
                if num_cluster_members > n_per_placer_file * self.min_cluster_proportion:
                    filtered_cluster_reps.update({cluster_id: self.cluster_reps[cluster_id]})
            self.cluster_reps = filtered_cluster_reps
            passed_count_ids = set(self.cluster_reps.keys())

            print(f'number of reps after count filtering: {len(self.cluster_reps)}')

            #filter cluster_reps by rscc
            rscc_cluster_reps = {}
            for cluster_id in self.cluster_reps:
                if self.cluster_rsccs[cluster_id] > self.rscc_cutoff:
                    rscc_cluster_reps.update({cluster_id: self.cluster_reps[cluster_id]})
            self.cluster_reps = rscc_cluster_reps
            passed_rscc_ids = set(self.cluster_reps.keys())

            print(f'number of reps after rscc filtering: {len(self.cluster_reps)}')

            #halogen RSCC filtering: reject reps whose full-ligand RSCC is
            #propped up by a disproportionately strong Br/I signal (see
            #_filterHalogenOverfit). Runs after RSCC filtering and before
            #per-placer_file de-duplication, so a rejected rep never gets the
            #chance to win its placer_file's slot below.
            self._filterHalogenOverfit()
            passed_halogen_ids = set(self.cluster_reps.keys())

            print(f'number of reps after halogen rscc filtering: {len(self.cluster_reps)}')

            #sulfonyl RSCC filtering: same as the halogen filter above, for
            #an S(=O)(=O) S and its bonded atoms (see _filterSulfonylOverfit).
            #Also before per-placer_file de-duplication, for the same reason.
            self._filterSulfonylOverfit()
            passed_sulfonyl_ids = set(self.cluster_reps.keys())

            print(f'number of reps after sulfonyl rscc filtering: {len(self.cluster_reps)}')

            #filter down to best structure from each placer_file
            filtered_cluster_reps = {}
            visited = []
            for cluster_id in self.cluster_reps:
                placer_file = self.cluster_reps[cluster_id][1]

                if placer_file not in visited:
                    visited.append(placer_file)

                    best_rscc = 0
                    best_cluster_id = None
                    for key in self.cluster_reps:
                        if self.cluster_reps[key][1] == placer_file:
                            if self.cluster_rsccs[key] > best_rscc:
                                best_rscc = self.cluster_rsccs[key]
                                best_cluster_id = key

                    filtered_cluster_reps.update({best_cluster_id: self.cluster_reps[best_cluster_id]})
            self.cluster_reps = filtered_cluster_reps
            accepted_ids = set(self.cluster_reps.keys())

            print(f'number of reps after file filtering: {len(self.cluster_reps)}')

            #clash filtering: pairwise clash detection between the remaining
            #cluster reps (see _filter_clashes) - whenever two reps clash,
            #the lower-rscc one is greedily dropped.
            self._filter_clashes()

            #work out, for every raw cluster produced by _spatialClustering,
            #exactly why it did or didn't make it into the final cluster_reps:
            #the first filtering stage it failed, or 'accepted' if it made it
            #all the way through (including surviving clash filtering).
            cluster_status = {}
            for cluster_id in unfiltered_cluster_reps:
                if cluster_id not in passed_count_ids:
                    cluster_status[cluster_id] = 'failed_count_cutoff'
                elif cluster_id not in passed_rscc_ids:
                    cluster_status[cluster_id] = 'failed_rscc_cutoff'
                elif cluster_id not in passed_halogen_ids:
                    cluster_status[cluster_id] = 'failed_halogen_rscc_floor'
                elif cluster_id not in passed_sulfonyl_ids:
                    cluster_status[cluster_id] = 'failed_sulfonyl_rscc_floor'
                elif cluster_id not in accepted_ids:
                    cluster_status[cluster_id] = 'lost_per_placer_file_dedup'
                elif cluster_id in self.clash_rejected_ids:
                    partner_id = self.clash_partners[cluster_id]
                    partner_placer_file = unfiltered_cluster_reps[partner_id][1]
                    cluster_status[cluster_id] = (
                        f'failed_clash_filter (vs {partner_placer_file})'
                    )
                else:
                    cluster_status[cluster_id] = 'accepted'

            #output cluster models - this csv contains only the final,
            #filtered/accepted cluster representatives
            cluster_summary = output_folder + '/cluster_reps.csv'
            self._write_cluster_reps_csv(self.cluster_reps, self.cluster_rsccs, cluster_summary)

            #write out full clustering information for every input placer model
            #conformer (every placer_file/index pair that was scored) - not just
            #the ones that made the top-N cut and were actually clustered, and
            #not just the final accepted representatives - so every conformer
            #can be traced to its cluster, that cluster's representative, and
            #the reason the cluster was accepted or rejected. Conformers that
            #were never passed to _spatialClustering (because they didn't make
            #the top-N score cut) get a 'not_clustered' status.
            cluster_members_csv = output_folder + '/cluster_members.csv'
            self._write_cluster_members_csv(
                self.clusters, self.scores, unfiltered_cluster_reps,
                unfiltered_cluster_rsccs, cluster_status, self.halogen_rscc_without_halogen,
                self.sulfonyl_rscc_without_sulfonyl, cluster_members_csv
            )
            print(f'full cluster membership and rejection reasons written to {cluster_members_csv}')

            cluster_models = []
            for cluster_id in self.cluster_reps:
                placer_file = self.cluster_reps[cluster_id][1]
                index = self.cluster_reps[cluster_id][2]

                cluster_model = self.base_binding_sites[placer_file].copy()
                cluster_model.coor = self.coor_sets[placer_file][index]
                cluster_model.b = 20
                cluster_models.append(cluster_model)

            cluster_model_path = output_folder + '/cluster_rep_models.pdb'
            self._write_multimodel_pdb(cluster_models,cluster_model_path)
        finally:
            sys.stdout = original_stdout
            log_file.close()

    def _write_cluster_reps_csv(self, cluster_reps, cluster_rsccs, path):
        """
        Writes a placer_file,index,mse,cluster,rscc,num_members csv for the
        given cluster_reps/cluster_rsccs dicts. Used both for the full
        unfiltered set of cluster representatives and for the final filtered
        set, so both csvs share the same columns and can be compared
        directly - including which placer_file and conformer index within it
        each cluster rep came from.

        The 'mse' column is kept under that name for schema compatibility
        with downstream consumers (see module docstring); its value here is
        the representative's first-event-map RSCC, the same score used to
        select it in _selectClusterRepresentative.
        """
        with open(path, 'w+') as f:
            f.write('placer_file,index,mse,cluster,rscc,num_members')
            f.write('\n')
            for cluster_id in cluster_reps:
                mse = cluster_reps[cluster_id][0]
                placer_file = cluster_reps[cluster_id][1]
                index = cluster_reps[cluster_id][2]
                rscc = cluster_rsccs[cluster_id]
                num_members = cluster_reps[cluster_id][4]

                f.write(f'{placer_file},{index},{mse},{cluster_id},{rscc},{num_members}')
                f.write('\n')

    def _write_cluster_members_csv(self, clusters, scores, cluster_reps, cluster_rsccs,
                                    cluster_status, halogen_rscc_without_halogen,
                                    sulfonyl_rscc_without_sulfonyl, path):
        """
        Writes a csv covering every input placer model conformer that was
        scored (every placer_file/index pair in `scores`), with its cluster
        assignment and enough information to trace *why* that cluster's
        representative was accepted or rejected:

          cluster                  : the spatial cluster this conformer belongs to
          cluster_rep_placer_file,
          cluster_rep_index        : identifies the model that represents (and
                                      effectively supersedes) this conformer's
                                      cluster - i.e. the cluster's chosen
                                      representative, which is what actually
                                      gets carried forward into RSCC scoring
                                      and filtering
          cluster_rscc             : the RSCC computed for that representative
          halogen_rscc_without_halogen : only populated for a representative
                                      whose ligand contains Br/I (see
                                      _filterHalogenOverfit) - its RSCC with
                                      the halogen excluded; empty otherwise
          sulfonyl_rscc_without_sulfonyl : same, for a representative whose
                                      ligand contains an S(=O)(=O) group (see
                                      _filterSulfonylOverfit) - its RSCC with
                                      its sulfonyl S atom(s) and their
                                      directly bonded heavy atoms excluded
          cluster_status           : 'accepted', 'failed_count_cutoff',
                                      'failed_rscc_cutoff',
                                      'failed_halogen_rscc_floor',
                                      'failed_sulfonyl_rscc_floor',
                                      'lost_per_placer_file_dedup', or
                                      'failed_clash_filter (vs <placer_file>)'
                                      - why the representative (and therefore
                                      every member of this cluster) did or
                                      didn't make it into the final
                                      cluster_reps.csv

        Conformers that were never passed to _spatialClustering (because they
        didn't make the top-N score cut) get an empty 'cluster' value and a
        'not_clustered' status, so the full set of input conformers and their
        scores stays inspectable in one place, with cluster membership and
        rejection reasons shown wherever they apply.

        `clusters` is self.clusters (cluster_id -> list of
        (score, placer_file, index, ligand_coor) tuples). `scores` is
        self.scores (placer_file -> list of first-event-map RSCC scores,
        written under the legacy 'mse' column name - see module docstring -
        one per conformer index). `cluster_reps`/`cluster_rsccs` should be
        the *unfiltered* snapshots covering every raw cluster_id.
        `cluster_status` maps every raw cluster_id to its final disposition.
        `halogen_rscc_without_halogen` is self.halogen_rscc_without_halogen
        (cluster_id -> halogen-less RSCC, only for halogen-containing reps
        that were actually checked by _filterHalogenOverfit).
        `sulfonyl_rscc_without_sulfonyl` is the same for _filterSulfonylOverfit.
        """
        cluster_of = {}
        for cluster_id, members in clusters.items():
            for score, placer_file, index, ligand_coor in members:
                cluster_of[(placer_file, index)] = cluster_id

        with open(path, 'w+') as f:
            f.write('placer_file,index,mse,cluster,cluster_rep_placer_file,'
                    'cluster_rep_index,cluster_rscc,halogen_rscc_without_halogen,'
                    'sulfonyl_rscc_without_sulfonyl,cluster_status')
            f.write('\n')
            for placer_file, score_list in scores.items():
                for index, mse in enumerate(score_list):
                    cluster_id = cluster_of.get((placer_file, index), '')
                    if cluster_id == '':
                        rep_placer_file = ''
                        rep_index = ''
                        rscc = ''
                        halogen_rscc = ''
                        sulfonyl_rscc = ''
                        status = 'not_clustered'
                    else:
                        rep_placer_file = cluster_reps[cluster_id][1]
                        rep_index = cluster_reps[cluster_id][2]
                        rscc = cluster_rsccs[cluster_id]
                        halogen_rscc = halogen_rscc_without_halogen.get(cluster_id, '')
                        sulfonyl_rscc = sulfonyl_rscc_without_sulfonyl.get(cluster_id, '')
                        status = cluster_status[cluster_id]

                    f.write(f'{placer_file},{index},{mse},{cluster_id},{rep_placer_file},'
                            f'{rep_index},{rscc},{halogen_rscc},{sulfonyl_rscc},{status}')
                    f.write('\n')

    def _rsccForEventMap(self, ligand, ligand_coor, event_map_name):
        """
        Computes the RSCC of ligand_coor (matching ligand's atom order)
        against a single named event map (a key of self.event_maps). Shared
        by _bestRsccAcrossEventMaps (which picks the best-fitting map) and
        _filterHalogenOverfit (which must reuse one specific, already-chosen
        map rather than re-searching for the best one - see there for why).
        """
        scaled_bulk_solvent = 0 #from qfit, maybe should be different
        default_bfactor = 20 #can change

        #make a transformer for this structure
        transformer = get_transformer("qfit", ligand, self.event_maps_models[event_map_name])

        #convert and score this set of rotamers
        mask = transformer.get_conformers_mask([ligand_coor], self._rmask)
        target = self.event_maps[event_map_name].array[mask]

        for density in transformer.get_conformers_densities([ligand_coor],[default_bfactor]):
            model = density[mask]
            np.maximum(model, scaled_bulk_solvent, out=model)
            correlation_matrix = np.corrcoef(model, target)
            rscc = correlation_matrix[0, 1]

        return rscc

    def _bestRsccAcrossEventMaps(self, ligand, ligand_coor):
        """
        Returns (best_rscc, best_event_map_name): the RSCC of ligand_coor
        against whichever loaded event map it fits best, and that map's name
        (so a later, separate RSCC computation - see _filterHalogenOverfit -
        can be pinned to the exact same map instead of independently
        re-maxing over every map again).
        """
        best_rscc = None
        best_event_map_name = None
        for event_map_name in list(self.event_maps.keys()):
            rscc = self._rsccForEventMap(ligand, ligand_coor, event_map_name)
            if best_rscc is None or rscc > best_rscc:
                best_rscc = rscc
                best_event_map_name = event_map_name
        return best_rscc, best_event_map_name

    def _calcRSCCofClusters(self):
        self.cluster_rsccs = {}
        self.cluster_best_event_map = {}
        for cluster_id in self.cluster_reps:
            placer_file = self.cluster_reps[cluster_id][1]
            ligand_coor = self.cluster_reps[cluster_id][3]

            #extract ligand from binding site and coor sets
            ligand = self.base_binding_sites[placer_file].extract('resname LIG')

            best_rscc, best_event_map_name = self._bestRsccAcrossEventMaps(ligand, ligand_coor)
            self.cluster_rsccs[cluster_id] = best_rscc
            self.cluster_best_event_map[cluster_id] = best_event_map_name

    def _filterHalogenOverfit(self):
        """
        Guards against Br/I's disproportionately large contribution to RSCC:
        a heavy halogen's strong, highly localized density signal can make a
        cluster rep's full-ligand RSCC look good even when the rest of the
        ligand fits the density poorly (e.g. x4158, where an iodine's fit
        inflated one cluster's RSCC over a visually better-fit competing
        cluster).

        For every current cluster rep (i.e. those that already passed count
        and RSCC filtering) whose ligand contains a Br or I atom, recomputes
        RSCC with every Br/I atom excluded, against the *same* event map that
        produced self.cluster_rsccs[cluster_id] (self.cluster_best_event_map,
        set by _calcRSCCofClusters) - deliberately not re-searching for that
        sub-ligand's own best-fitting map, since switching maps could make the
        halogen-less score look arbitrarily good or bad for reasons unrelated
        to the halogen itself. Rejects the rep if that halogen-less RSCC falls
        below self.halogen_rscc_floor.

        Note this is an absolute floor on the halogen-less RSCC, not a cap on
        how much the RSCC is allowed to drop: a rep with a very high
        full-ligand RSCC can tolerate a large *drop* and still be a perfectly
        good fit (e.g. 0.96 -> 0.63 is still a real, usable correlation), so
        thresholding on the drop itself would reject good reps just for
        starting from a high full-ligand RSCC. Thresholding on the resulting
        value directly asks the right question: does the rest of the ligand,
        on its own, fit the density at all?

        Runs after RSCC filtering and before per-placer_file de-duplication,
        so a rejected rep never gets the chance to win its placer_file's slot
        there, and a different, non-overfit cluster from that same
        placer_file can be selected instead.

        Records:
        self.halogen_rejected_ids       : set of cluster_ids dropped by this filter
        self.halogen_rscc_without_halogen : cluster_id -> the halogen-less RSCC,
                                     for every halogen-containing rep that was
                                     checked (kept or rejected) - empty for
                                     reps without a Br/I atom.
        """
        self.halogen_rejected_ids = set()
        self.halogen_rscc_without_halogen = {}

        kept_cluster_reps = {}
        for cluster_id, rep in self.cluster_reps.items():
            placer_file = rep[1]
            ligand_coor = rep[3]

            ligand = self.base_binding_sites[placer_file].extract('resname LIG')
            # Flatten (_selection -> None) before using a boolean mask with
            # get_selected_structure below - matches the pattern already used
            # on self.base_structure/_collapse_altlocs: get_selected_structure
            # applies the given selection directly against the object's raw
            # _atoms pool, bypassing any selection already on `ligand` (the
            # one narrowing it down to just the LIG residue), so a mask built
            # from the current (already-LIG-only) view would be the wrong
            # length/indexing unless that pending selection is flattened in
            # first.
            flat_ligand = ligand.get_selected_structure(None)

            elements = np.array([e.strip().upper() for e in flat_ligand.e])
            halogen_mask = np.isin(elements, ['BR', 'I'])

            if not halogen_mask.any():
                kept_cluster_reps[cluster_id] = rep
                continue

            sub_ligand = flat_ligand.get_selected_structure(~halogen_mask)
            sub_ligand_coor = ligand_coor[~halogen_mask]

            event_map_name = self.cluster_best_event_map[cluster_id]
            rscc_without_halogen = self._rsccForEventMap(sub_ligand, sub_ligand_coor, event_map_name)
            self.halogen_rscc_without_halogen[cluster_id] = rscc_without_halogen

            if rscc_without_halogen < self.halogen_rscc_floor:
                self.halogen_rejected_ids.add(cluster_id)
            else:
                kept_cluster_reps[cluster_id] = rep

        self.cluster_reps = kept_cluster_reps

    def _filterSulfonylOverfit(self):
        """
        Same as _filterHalogenOverfit, for an S(=O)(=O) group: the S and its
        bonded atoms give a strong, localized density signal that can prop up a
        cluster rep's full-ligand RSCC when the rest of the ligand fits
        poorly (sulfonyl-containing fragments were overrepresented among
        false positives in the pxr_unknown manual review).

        For every current cluster rep whose ligand contains the atoms named
        in self.sulfonyl_atom_names (from the ligand's restraint dictionary -
        see sulfonyl_atom_names), recomputes RSCC with those atoms excluded,
        against the same event map as self.cluster_rsccs[cluster_id], and
        rejects the rep if it falls below self.sulfonyl_rscc_floor. Each
        filter excludes only its own atoms, so a ligand with both a Br/I and
        an S(=O)(=O) group is checked by both independently.

        Records:
        self.sulfonyl_rejected_ids           : set of cluster_ids dropped by this filter
        self.sulfonyl_rscc_without_sulfonyl  : cluster_id -> the sulfonyl-less RSCC,
                                        for every checked rep (kept or rejected)
        """
        self.sulfonyl_rejected_ids = set()
        self.sulfonyl_rscc_without_sulfonyl = {}
        if not self.ligand_cifs:
            print('no --ligand_cif given: sulfonyl rscc filtering skipped')
            return
        print(f'sulfonyl atoms (from {len(self.ligand_cifs)} ligand cif(s)): '
              f'{sorted(self.sulfonyl_atom_names) or "none"}')
        if not self.sulfonyl_atom_names:
            return

        kept_cluster_reps = {}
        for cluster_id, rep in self.cluster_reps.items():
            placer_file = rep[1]
            ligand_coor = rep[3]

            # Flatten before masking - see _filterHalogenOverfit.
            ligand = self.base_binding_sites[placer_file].extract('resname LIG')
            flat_ligand = ligand.get_selected_structure(None)

            names = np.array([n.strip() for n in flat_ligand.name])
            sulfonyl_mask = np.isin(names, list(self.sulfonyl_atom_names))
            if sulfonyl_mask.sum() != len(self.sulfonyl_atom_names):
                missing = sorted(self.sulfonyl_atom_names - set(names[sulfonyl_mask]))
                raise ValueError(f'{placer_file}: ligand is missing sulfonyl atom(s) {missing} '
                                 f'named in --ligand_cif (or has duplicate names)')

            sub_ligand = flat_ligand.get_selected_structure(~sulfonyl_mask)
            sub_ligand_coor = ligand_coor[~sulfonyl_mask]

            event_map_name = self.cluster_best_event_map[cluster_id]
            rscc_without_sulfonyl = self._rsccForEventMap(sub_ligand, sub_ligand_coor, event_map_name)
            self.sulfonyl_rscc_without_sulfonyl[cluster_id] = rscc_without_sulfonyl

            if rscc_without_sulfonyl < self.sulfonyl_rscc_floor:
                self.sulfonyl_rejected_ids.add(cluster_id)
            else:
                kept_cluster_reps[cluster_id] = rep

        self.cluster_reps = kept_cluster_reps

    def _filter_clashes(self):
        """
        Performs pairwise clash detection between every ligand conformer in
        self.cluster_reps (the current filtered set of cluster
        representatives - i.e. those that already passed the rscc cutoff and
        per-placer_file dedup).

        Whenever two cluster reps clash, the one with the lower RSCC
        (self.cluster_rsccs) is rejected. This is resolved greedily: the
        remaining rep with the highest RSCC is kept, everything that clashes
        with it is rejected, and this repeats among what's left - so a
        rejection by a higher-RSCC neighbor can never be "un-rejected" by a
        separate pairwise comparison against a lower-RSCC one.

        Two ligand atoms are considered clashing if the distance between them
        is less than self.clash_vdw_scale * (vdw_radius_i + vdw_radius_j). Two
        ligand conformers clash if any pair of atoms (one from each) clash.
        All ligand_coor arrays share the same atom ordering, so a single VDW
        radius list (pulled from any base binding site's ligand) applies to
        every conformer.

        Records, for every cluster_id that entered this method, whether it
        was kept or rejected due to clashing:
        self.clash_rejected_ids : set of cluster_ids dropped because a
                                    higher-RSCC rep clashed with them
        self.clash_partners     : cluster_id -> the single kept cluster_id
                                    that caused its rejection (populated only
                                    for rejected cluster_ids)
        """
        self.clash_rejected_ids = set()
        self.clash_partners = {}

        if not self.cluster_reps:
            return

        # VDW radii for the ligand atoms - order matches ligand_coor ordering
        # since all ligand coordinate sets were reordered to match this same
        # reference atom order.
        first_key = list(self.base_binding_sites.keys())[0]
        ligand = self.base_binding_sites[first_key].extract("resname LIG")
        vdw_radii = np.asarray(ligand.vdw_radius)

        cluster_ids = list(self.cluster_reps.keys())
        n = len(cluster_ids)
        ligand_coors = [self.cluster_reps[cid][3] for cid in cluster_ids]

        # sum of radii for every pair of atoms, scaled by the cutoff -> clash
        # distance threshold matrix (n_atoms x n_atoms)
        radii_sum = vdw_radii[:, None] + vdw_radii[None, :]
        clash_threshold = self.clash_vdw_scale * radii_sum

        # build the clash graph: an edge between two cluster reps if ANY pair
        # of atoms (one from each ligand) is closer than its clash threshold
        clash_matrix = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                diff = ligand_coors[i][:, None, :] - ligand_coors[j][None, :, :]
                dists = np.linalg.norm(diff, axis=-1)
                if np.any(dists < clash_threshold):
                    clash_matrix[i, j] = True
                    clash_matrix[j, i] = True

        n_clashing_pairs = int(clash_matrix.sum() / 2)
        print(f'found {n_clashing_pairs} clashing pairs among {n} cluster reps')

        # greedy resolution: repeatedly keep the highest-rscc remaining rep,
        # reject everything that clashes with it, and continue among the rest
        remaining = set(range(n))
        kept_indices = set()

        while remaining:
            best_i = max(remaining, key=lambda i: self.cluster_rsccs[cluster_ids[i]])
            kept_indices.add(best_i)
            remaining.discard(best_i)

            clashing_with_best = [i for i in remaining if clash_matrix[best_i, i]]
            for i in clashing_with_best:
                rejected_id = cluster_ids[i]
                self.clash_rejected_ids.add(rejected_id)
                self.clash_partners[rejected_id] = cluster_ids[best_i]
                remaining.discard(i)

        kept_ids = {cluster_ids[i] for i in kept_indices}
        self.cluster_reps = {cid: self.cluster_reps[cid] for cid in kept_ids}

        print(f'number of reps after clash filtering: {len(self.cluster_reps)}')

    def _selectClusterRepresentative(self, members):
        """
        Chooses which member of a spatial cluster becomes that cluster's
        representative model. `members` is a list of
        (score, placer_file, index, ligand_coor) tuples belonging to one
        cluster (the same shape as the entries in self.clusters[cluster_id]).

        Picks the member with the highest RSCC against the first event map
        (self.scores, via _convertAndScoreLigand), i.e. the conformer that
        correlates best with that map's density - scale- and
        offset-invariant by construction (see module docstring).
        """
        return max(members, key=lambda member: member[0])

    def _spatialClustering(self, top_n):
        """Spatially clusters the ligands of the top_n models based on
        distance between conformers.

        The distance metric is controlled by self.clustering_mode:
          - 'all-atom' (default): pairwise per-atom RMSD between two
            conformers' full ligand geometry -- sensitive to differences in
            ligand pose/orientation, not just where it sits.
          - 'centroid': distance between each conformer's single ligand
            centroid (mean position of its atoms) -- groups conformers by
            where the ligand sits, ignoring differences in its pose at that
            location.

        Either way, the tree is cut at self.clustering_cutoff (Å).
        """

        # extract just the ligand coordinates for every entry, tracking provenance
        ligand_coor_sets = []
        entry_labels = []       # human readable "placer_file, index" for dendrogram leaves
        entry_info = []   

        for score, placer_file, index in top_n:
            coor_set = self.coor_sets[placer_file][index]
            ligand_coor = coor_set[-self.ligand_size:, :]

            ligand_coor_sets.append(ligand_coor)
            entry_labels.append(f'{Path(placer_file).stem}_{index}')
            entry_info.append((score,placer_file,index,ligand_coor))

        n_entries = len(ligand_coor_sets)

        # scipy's squareform/linkage need at least 2 observations to build a
        # distance matrix (an empty or single-entry condensed distance array
        # raises "The number of observations cannot be determined on an
        # empty distance matrix") - handle both cases directly rather than
        # letting that exception propagate. n_entries == 0 happens whenever
        # every candidate conformer got filtered out upstream (not a bug -
        # just means this dataset/binding site had nothing survive), and
        # should still produce a valid (empty) cluster_reps.csv rather than
        # crashing the whole filter run.
        if n_entries == 0:
            self.clusters = {}
            self.cluster_reps = {}
            return

        if n_entries == 1:
            self.clusters = {1: [entry_info[0]]}
            rep = self._selectClusterRepresentative(self.clusters[1])
            self.cluster_reps = {1: rep + (1,)}
            return

        # build the pairwise distance matrix between ligand conformers, using
        # either full all-atom RMSD or centroid-to-centroid distance
        # depending on self.clustering_mode
        if self.clustering_mode == 'centroid':
            centroids = np.array([coor.mean(axis=0) for coor in ligand_coor_sets])

        dist_matrix = np.zeros((n_entries, n_entries))
        for i in range(n_entries):
            for j in range(i + 1, n_entries):
                if self.clustering_mode == 'centroid':
                    distance = np.linalg.norm(centroids[i] - centroids[j])
                else:
                    diff = ligand_coor_sets[i] - ligand_coor_sets[j]
                    distance = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
                dist_matrix[i, j] = distance
                dist_matrix[j, i] = distance

        condensed_dist = squareform(dist_matrix, checks=False)
        linkage_matrix = linkage(condensed_dist, method='average')

        # cut the tree at the configured distance cutoff: any two leaves are
        # in the same cluster if the distance at which their branches merge
        # is <= self.clustering_cutoff
        rmsd_cutoff = self.clustering_cutoff
        cluster_ids = fcluster(linkage_matrix, t=rmsd_cutoff, criterion='distance')
        self.cluster_assignments = cluster_ids  # 1-indexed cluster id per entry, same order as entry_labels/entry_provenance

        # write out the dendrogram
        output_folder = str(self.dir) + '/' + self.output_folder
        os.makedirs(output_folder, exist_ok=True)
        dendrogram_path = output_folder + '/ligand_dendrogram.png'

        fig, ax = plt.subplots(figsize=(max(8, n_entries * 0.3), 6))
        dendrogram(
            linkage_matrix,
            labels=entry_labels,
            ax=ax,
            leaf_rotation=90,
            color_threshold=rmsd_cutoff,      # color links below this distance by cluster
            above_threshold_color='lightgray' # links merging above cutoff (between clusters)
        )

        distance_label = 'centroid distance' if self.clustering_mode == 'centroid' else 'all-atom RMSD'
        ax.set_xlabel('placer_file, index')
        ax.set_ylabel(f'{distance_label} (\u00c5)')
        ax.set_title(f'Hierarchical clustering of top ligand conformers (average linkage, {distance_label})')
        fig.tight_layout()
        fig.savefig(dendrogram_path, dpi=200)
        plt.close(fig)

        clusters = {}
        for i, cluster_id in enumerate(cluster_ids):
            if cluster_id not in clusters:
                clusters.update({cluster_id: []})
            clusters[cluster_id].append(entry_info[i])
        self.clusters = clusters

        # pick each cluster's representative conformer (the member with the
        # highest first-event-map RSCC - see _selectClusterRepresentative)
        self.cluster_reps = {}
        for cluster_id in clusters:
            cluster_size = len(clusters[cluster_id])
            rep = self._selectClusterRepresentative(clusters[cluster_id])
            self.cluster_reps[cluster_id] = rep + (cluster_size,)


    def _collapse_altlocs(self, structure):
        """Keep at most one non-blank-altloc conformer per residue (chain, resi,
        icode), picking the alphabetically-first altloc code; atoms with a blank
        altloc (shared across conformers, or simply unsplit residues) are always
        kept.

        A residue modeled with genuine alternate conformations (e.g. altloc
        'A'/'B', as real crystal structures in this binding site sometimes have)
        otherwise ends up with two atom_groups in the same residue_group, which
        breaks any code assuming a residue has exactly one atom_group
        (only_atom_group(), used in _getBaseBindingSite and
        _getBindingSiteConformers) - and doubles that residue's atom count
        relative to a PLACER model, which never has altlocs, so downstream
        coor_set indexing (_getBindingSiteConformers, and the
        self.base_binding_sites[placer_file]/self.coor_sets[placer_file][index]
        pairing used to build cluster_model.coor) would otherwise silently go out
        of sync.

        Uses get_selected_structure (not extract) so the dropped atoms are
        actually removed from the rebuilt _pdb_hierarchy, not just filtered out
        of the flat atom view - only_atom_group() and other hierarchy-walking
        code in this file read self.base_structure._pdb_hierarchy directly, which
        extract()'s selection mask does not affect.
        """
        altloc = structure.altloc
        non_blank = altloc != ""
        if not non_blank.any():
            return structure

        chain = structure.chain
        resi = structure.resi
        icode = structure.icode

        chosen_altloc = {}
        for c, r, ic, al in zip(chain[non_blank], resi[non_blank], icode[non_blank], altloc[non_blank]):
            key = (c, r, ic)
            if key not in chosen_altloc or al < chosen_altloc[key]:
                chosen_altloc[key] = al

        keep = ~non_blank
        for i in np.where(non_blank)[0]:
            key = (chain[i], resi[i], icode[i])
            if altloc[i] == chosen_altloc[key]:
                keep[i] = True

        return structure.get_selected_structure(keep)

    def _determineBindingSite(self, models):
        """Determines where binding site is.
        Binding Site includes all residues in any of the Placer models
        and the ligand.
        """

        time0 = time.time()
        residues_in_binding_site = {}

        for model in models:
            for chain in model._pdb_hierarchy.only_model().chains():
                chain_id = chain.id.strip()

                if chain_id not in residues_in_binding_site:
                    residues_in_binding_site.update({chain_id: []})

                for residue in chain.residue_groups():
                    res_num = int(residue.resseq)
                    if res_num not in residues_in_binding_site[chain_id]:
                        residues_in_binding_site[chain_id].append(res_num)

        # print(f'found binding pocket in {time.time() - time0} seconds')

        return residues_in_binding_site
    
    def _getBaseBindingSite(self, placer_file):
        """Makes a substructure corresponding to all residues in the binding site
        from residues in the base structure.
        """

        time0 = time.time()
        
        heavy_atom_dict = {'GLY': 4, 'ALA': 5, 'VAL': 7, 'LEU': 8, 'ILE': 8,
                           'PRO': 7, 'PHE': 11, 'MET': 8, 'CYS': 6, 'TRP': 14,
                           'SER': 6, 'THR': 7, 'GLN': 9, 'ASN': 8, 'TYR': 12,
                           'HIS': 10, 'LYS': 9, 'ARG': 11, 'ASP': 8, 'GLU': 9}
        
        base_bindingsite = None

        for chain_id in list(self.binding_site_residues[placer_file].keys()):
            for res_num in self.binding_site_residues[placer_file][chain_id]:
                residue = self.base_structure.extract(f"chain {chain_id} and resid {res_num}")
                    
                #getting residue identity is annoyingly long winded
                base_chain = [ch for ch in self.base_structure._pdb_hierarchy.only_model().chains() if ch.id.strip() == chain_id][0]
                res = [res for res in base_chain.residue_groups() if int(res.resseq) == res_num][0]
                res_identity = res.only_atom_group().resname.strip()

                ##This checks if the residue has all the atoms it should in the supplied cif
                if res_identity in heavy_atom_dict:
                    if residue.natoms != heavy_atom_dict[res_identity]:
                        print(f'{res_identity} {chain_id}{res_num} only has {residue.natoms} instead of an expected {heavy_atom_dict[res_identity]} atoms')

                if base_bindingsite is None:
                    base_bindingsite = residue
                else:
                    base_bindingsite = base_bindingsite.combine(residue)

        # print(f'Built base binding site in {time.time() - time0}')

        return base_bindingsite
    
    def _getBindingSiteConformers(self, models, placer_file):
        """This function gets the coors of all conformers of the binding site for each of the placer models
        Since not all placer models contain all residues of the binding site, if a binding site
        residue is not present in the placer model, it takes it from the base model instead."""

        ##The pdb reader will reorder ligand atoms by alphabetical order. We need to undo this and match them to the input structure
        #Practically, since all we care about is extracting the PLACER coordinates in the right order, we don't need to alter the pdb_hierarchy
        #We just need to change the order of the _atoms for each placer model.
        #We also have to do it for each placer model

        # Get reference ligand atom order from target hierarchy traversal
        ref_lig_atom_names = []
        for chain in self.base_structure._pdb_hierarchy.only_model().chains():
            for res in chain.residue_groups():
                if res.only_atom_group().resname.strip() == 'LIG':
                    for atom_group in res.atom_groups():
                        for atom in atom_group.atoms():
                            ref_lig_atom_names.append(atom.name.strip())

        coor_sets = []
        for j,model in enumerate(models):

            # Split placer model atoms into non-ligand and ligand
            non_lig_atoms = []
            lig_atom_dict = {}
            for atom in model._atoms:
                if atom.parent().resname.strip() == 'LIG':
                    lig_atom_dict[atom.name.strip()] = atom
                else:
                    non_lig_atoms.append(atom)

            # Reorder ligand atoms to match reference
            lig_atoms_reordered = [lig_atom_dict[name] for name in ref_lig_atom_names]

            # Remove last n atoms (the ligand) and reappend in correct order
            n_lig = len(ref_lig_atom_names)

            # Split the atom array
            protein_atoms = model._atoms[:-n_lig]  # all but last n
            lig_atom_dict = {atom.name.strip(): atom for atom in model._atoms[-n_lig:]}
            assert len(lig_atom_dict) == n_lig

            # Reorder ligand atoms to match reference
            lig_atoms_reordered = [lig_atom_dict[name] for name in ref_lig_atom_names]

            # Rebuild _atoms array
            reordered_lig = iotbx.pdb.hierarchy.af_shared_atom(lig_atoms_reordered)
            new_atoms = protein_atoms.deep_copy()
            new_atoms.extend(reordered_lig)
            model._atoms = new_atoms

            #get conformers
            coor_set_list = []
            for chain_id in list(self.binding_site_residues[placer_file].keys()):
                for res_num in self.binding_site_residues[placer_file][chain_id]:
                    
                    #get residue from placer model if possible, else get it from the base mdoel
                    residue = model.extract(f'chain {chain_id} and resid {res_num}')
                    if residue.natoms == 0:
                        residue = self.base_structure.extract(f'chain {chain_id} and resid {res_num}')

                    for i in range(residue.coor.shape[0]):
                        coor_set_list.append(residue.coor[i,:])

            coor_set = np.array(coor_set_list)

            #Check for nans in coor set
            nan_flag = np.isnan(coor_set).any()
            if nan_flag:
                raise ValueError('Something went wrong building the placer conformers. At least 1 conformer has nan for a coor value.')

            coor_sets.append(coor_set)

        return coor_sets
    
    def _write_multimodel_pdb(self, models, output_path):
        with open(output_path, 'w') as out:
            for i, model in enumerate(models, start=1):
                out.write(f"MODEL     {i:4d}\n")
                for atom in model.get_selected_atoms():
                    atom_labels = atom.fetch_labels()
                    out.write("{}\n".format(atom_labels.format_atom_record_group()))
                out.write("ENDMDL\n")
            out.write("END\n")   

    def _convertAndScoreLigand(self, placer_file):
        """
        Scores every conformer sampled for placer_file against a single
        event map (the first one loaded) with RSCC (a Pearson correlation
        coefficient between model and target density) - see module docstring
        for why. Only the first event map is used here (a computational
        trade-off: different event maps for the same dataset correlate very
        highly with each other for RSCC-ranking purposes, and this runs once
        per sampled conformer, hundreds of times per placer_file). The
        eventually-selected cluster representatives are still rescored
        against every event map downstream, in _calcRSCCofClusters.
        """
        first_event_map_name = list(self.event_maps.keys())[0] #only use the 1st event map right now, could change
        scaled_bulk_solvent = 0 #from qfit, maybe should be different
        coor_set = self.coor_sets[placer_file]

        #extract ligand from binding site and coor sets
        ligand = self.base_binding_sites[placer_file].extract('resname LIG')
        self.ligand_size = ligand.natoms
        ligand_coor_set = [arr[-self.ligand_size:, :] for arr in coor_set]

        #make bfactor array
        default_bfactor = 20 #can change 

        #make a transformer for this structure
        transformer = get_transformer("qfit", ligand, self.event_maps_models[first_event_map_name])
        
        #convert and score this placer_file
        scores = []
        for coor in ligand_coor_set:
            mask = transformer.get_conformers_mask([coor], self._rmask) 

            for density in transformer.get_conformers_densities([coor],[default_bfactor]):
                model = density[mask]
            np.maximum(model,scaled_bulk_solvent,out=model)

            target = self.event_maps[first_event_map_name].array[mask]

            correlation_matrix = np.corrcoef(model, target)
            rscc = correlation_matrix[0, 1]
            scores.append(rscc)

        return scores
    
    def _convertAndScoreLigandAllEvents(self, placer_file):
        """Unused - kept for parity in case it's ever wired back in."""
        all_scores = {}
        for event_map_name in list(self.event_maps.keys()):
            scaled_bulk_solvent = 0 #from qfit, maybe should be different
            coor_set = self.coor_sets[placer_file]

            #extract ligand from binding site and coor sets
            ligand = self.base_binding_sites[placer_file].extract('resname LIG')
            self.ligand_size = ligand.natoms
            ligand_coor_set = [arr[-self.ligand_size:, :] for arr in coor_set]

            #make bfactor array
            default_bfactor = 20 #can change 

            #make a transformer for this structure
            transformer = get_transformer("qfit", ligand, self.event_maps_models[event_map_name])
            
            #convert and score this placer_file
            scores = []
            for coor in ligand_coor_set:
                mask = transformer.get_conformers_mask([coor], self._rmask) 

                for density in transformer.get_conformers_densities([coor],[default_bfactor]):
                    model = density[mask]
                np.maximum(model,scaled_bulk_solvent,out=model)

                target = self.event_maps[event_map_name].array[mask]

                correlation_matrix = np.corrcoef(model, target)
                rscc = correlation_matrix[0, 1]
                scores.append(rscc)
            all_scores.update({event_map_name: scores})
        
        return all_scores



def main():
    p = build_argparser()
    args = p.parse_args()
    placer_files = []
    for file in glob.glob(args.placer_files):
        placer_files.append(file)
    placer_files.sort()

    fit_ligand_files = []
    for file in glob.glob(args.fit_ligand_files):
        fit_ligand_files.append(file)
    fit_ligand_files.sort()

    filter = Filter(args.dataset, placer_files, fit_ligand_files, args.output_folder,
                     args.resolution, args.filter_proportion, args.min_cluster_proportion,
                     args.clash_vdw_scale, args.rscc_cutoff,
                     args.clustering_mode, args.clustering_cutoff,
                     args.halogen_rscc_floor, args.ligand_cif, args.sulfonyl_rscc_floor)
    filter.run()




if __name__ == '__main__':
    main()
