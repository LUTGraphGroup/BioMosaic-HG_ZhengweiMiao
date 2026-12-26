import sys
import argparse

argparser = argparse.ArgumentParser(sys.argv[0])

argparser.add_argument("--dataset",
                        type=str,
                        default='OpenBioLink',
                        choices=['OpenBioLink', 'PrimeKG', 'BioKG'],
                        # default = 'PrimeKG',
                        # default = 'BioKG',
                        help="dataset for training")

argparser.add_argument('--data_root', type=str, default='Datasets',
                    help='root directory containing one subdirectory per dataset')

argparser.add_argument('--mediator_type', type=str, default='auto',
                    choices=['auto', 'phenotype', 'pathway'],
                    help='second biological mediator; auto uses pathway only for BioKG')

argparser.add_argument('--phenotype_ontology_mode', type=str, default='none',
                    choices=['none', 'optional', 'required'],
                    help=('whether to add real HPO parent/child edges from '
                          'phenotype-phenotype.csv; required fails when the '
                          'audited extension file is absent'))

argparser.add_argument('--feature_mode', type=str, default='random',
                    choices=['auto', 'semantic', 'random'],
                    help='auto loads aligned *_features.npz files when present; semantic requires them')

argparser.add_argument('--semantic_feature_types', type=str, default='all',
                    help=("comma-separated node types that use semantic features, or 'all'; "
                          "use 'drug,gene' for the paper TraNce+ control"))

argparser.add_argument('--disabled_biological_node_types', type=str, default='',
                    help=('comma-separated mediator node types whose incident '
                          'hypergraph relations are removed for ablation: '
                          'gene, phenotype/pathway, protein'))

argparser.add_argument('--trainable_input_features', action='store_true',
                    help='fine-tune the raw input feature matrices end-to-end')

argparser.add_argument('--semantic_adapter_rank', type=int, default=0,
                    help=('rank of the bounded residual adapter applied to each '
                          'authoritative semantic feature matrix; 0 disables it'))

argparser.add_argument('--semantic_adapter_dropout', type=float, default=0.05,
                    help='dropout inside each low-rank semantic adapter')

argparser.add_argument('--semantic_adapter_max_scale', type=float, default=0.2,
                    help='upper bound on the learned semantic residual scale')

argparser.add_argument('--semantic_adapter_initial_scale', type=float, default=0.02,
                    help='initial semantic residual scale before task training')

argparser.add_argument('--semantic_anchor_weight', type=float, default=0.0,
                    help=('weight of the relative residual-energy penalty that '
                          'anchors adapters to the real source vectors'))

argparser.add_argument('--semantic_adapter_lr_multiplier', type=float, default=1.0,
                    help=('learning-rate multiplier for semantic adapters; '
                          'source semantic matrices remain frozen'))

argparser.add_argument('--semantic_adapter_node_gate', action='store_true',
                    help=('learn a bounded node-wise residual gate independently '
                          'inside each node-type semantic adapter'))
argparser.add_argument('--no_semantic_adapter_node_gate',
                    dest='semantic_adapter_node_gate', action='store_false',
                    help=('disable the node-wise residual gate inside semantic '
                          'adapters; required when the adapter rank is zero'))
argparser.set_defaults(semantic_adapter_node_gate=False)

argparser.add_argument('--reliability_dual_adapter', action='store_true',
                    help=('add a low-impact FiLM residual conditioned on '
                          'DDA-label-free semantic availability and supporting '
                          'structure; authoritative source matrices remain frozen'))
argparser.add_argument('--no_reliability_dual_adapter',
                    dest='reliability_dual_adapter', action='store_false',
                    help='disable the BioMosaic reliability-aware dual adapter')
argparser.set_defaults(reliability_dual_adapter=False)

argparser.add_argument('--dual_adapter_rank', type=int, default=16,
                    help='bottleneck rank of the reliability-aware dual adapter')

argparser.add_argument('--dual_adapter_dropout', type=float, default=0.05,
                    help='dropout inside the reliability-aware dual adapter')

argparser.add_argument('--dual_adapter_max_scale', type=float, default=0.20,
                    help='hard upper bound on the dual-adapter residual scale')

argparser.add_argument('--dual_adapter_initial_scale', type=float, default=0.05,
                    help='initial dual-adapter residual scale')

argparser.add_argument('--semantic_projection_mode', type=str, default='linear',
                    choices=['linear', 'progressive_residual'],
                    help=('linear reproduces Paper3.9; progressive_residual adds '
                          'a gated nonlinear bridge beside the direct projection'))

argparser.add_argument('--semantic_bridge_dim', type=int, default=256,
                    help=('intermediate dimension of the progressive semantic '
                          'projection; must be at least hidden_dim'))

argparser.add_argument('--semantic_projection_dropout', type=float, default=0.05,
                    help='dropout in the progressive semantic bridge and decoder')

argparser.add_argument('--semantic_projection_max_scale', type=float, default=0.5,
                    help='maximum learned scale of the progressive residual path')

argparser.add_argument('--semantic_projection_initial_scale', type=float, default=0.1,
                    help='initial scale of the progressive residual path')

argparser.add_argument('--semantic_reconstruction_weight', type=float, default=0.0,
                    help=('weight of source-semantic reconstruction from the '
                          'graph input bottleneck; 0 disables reconstruction'))

argparser.add_argument('--semantic_reconstruction_samples', type=int, default=256,
                    help=('maximum observed entities reconstructed per type and '
                          'graph encoding; 0 uses every observed entity'))

argparser.add_argument('--protein_mode', type=str, default='none',
                    choices=['auto', 'explicit', 'none'],
                    help=('protein integration mode; auto enables the explicit protein layer '
                          'when all required protein files exist'))

argparser.add_argument('--protein_graph', type=str, default='none',
                    choices=['none', 'recommended_binary', 'recommended_weighted'],
                    help='optional protein-protein similarity graph used by the explicit protein layer')

argparser.add_argument('--protein_graph_topk', type=int, default=16,
                    help=('maximum outgoing protein-similarity neighbors retained per protein; '
                          '0 keeps the complete thresholded graph'))

argparser.add_argument('--protein_gene_edge_policy', type=str, default='gated_parallel',
                    choices=['gated_parallel', 'replace_projected', 'parallel'],
                    help=('gated_parallel preserves the original drug/disease-to-gene TraNce '
                          'channels and adds protein messages through a low-weight learned gate; '
                          'parallel is retained as a legacy graph-structure alias'))

argparser.add_argument('--seed', type=int, default=1234, help='random seed')

argparser.add_argument('--num_layers', default=3, type=int, help='number of layers')

argparser.add_argument('--gpu', type=int, default=0,
                    help='gpu device')

argparser.add_argument('--lr', type=float, default=2e-4, help='learning rate')

argparser.add_argument('--epochs', type=int, default=1000, help='maximum training epochs')

argparser.add_argument('--batch_size', type=int, default=256, help='batch size')

argparser.add_argument('--patience', type=int, default=80, help='early stopping patience')

argparser.add_argument('--weight_decay', type=float, default=1e-3, help='AdamW weight decay')

argparser.add_argument('--K_fold', type=int, default=10, help='k-fold cross validation')

argparser.add_argument('--validation_ratio', type=float, default=0.1, help='validation set partition ratio')

argparser.add_argument('--dda_split_mode', type=str, default='pair',
                    choices=['pair', 'cold_drug', 'cold_disease'],
                    help=('pair preserves the original pair-wise K-fold protocol; '
                          'cold_drug and cold_disease enforce entity-disjoint '
                          'DDA folds while retaining DDA-label-free biological '
                          'side information'))

argparser.add_argument('--cold_start_partition_protocol', type=str,
                    default='balanced_kfold',
                    choices=['balanced_kfold', 'trance_random_repeated'],
                    help=('balanced_kfold assigns every cold entity to exactly '
                          'one edge-balanced test fold; '
                          'trance_random_repeated independently samples a '
                          'fixed fraction of cold entities in every repeat'))

argparser.add_argument('--cold_start_test_ratio', type=float, default=0.20,
                    help=('cold-side entity fraction held out as test in each '
                          'trance_random_repeated repeat'))

argparser.add_argument('--cold_start_full_ranking', action='store_true',
                    help=('for entity cold-start runs, rank the complete opposite '
                          'entity candidate set and report macro MRR, Recall@K '
                          'and NDCG@K from the pre-registered primary checkpoint'))
argparser.add_argument('--no_cold_start_full_ranking',
                    dest='cold_start_full_ranking', action='store_false',
                    help='disable full-candidate cold-start ranking evaluation')
argparser.set_defaults(cold_start_full_ranking=False)

argparser.add_argument('--negative_rate', type=float, default=1.0,help='negative_rate')

argparser.add_argument('--negative_strategy', type=str, default="random", help='negative sampling strategy')

argparser.add_argument('--split_specific_negative_sampling',
                    action='store_true',
                    help=('sample independent, non-overlapping negative pools '
                          'inside each fold so train/validation/test can use '
                          'different class ratios'))

argparser.add_argument('--fixed_global_evaluation_pool',
                    action='store_true',
                    help=('associate every known positive with a reproducible '
                          'fixed-size group of global unobserved DDA pairs, '
                          'partition positives and negative groups with the '
                          'same folds, and reserve the complete evaluation '
                          'pool from all extra training negatives'))
argparser.add_argument('--no_fixed_global_evaluation_pool',
                    dest='fixed_global_evaluation_pool', action='store_false',
                    help=('disable the pair-wise fixed global pool; entity '
                          'cold-start protocols require fold-specific negatives '
                          'restricted to the held-out entity domain'))
argparser.set_defaults(fixed_global_evaluation_pool=False)

argparser.add_argument('--dda_split_seed', type=int, default=1234,
                    help=('seed used only for DDA folds and fixed evaluation '
                          'negatives; it is intentionally independent of the '
                          'model training --seed'))

argparser.add_argument('--train_negative_rate', type=float, default=1.0,
                    help=('unobserved drug-disease pairs per positive in the '
                          'training partition when split-specific sampling is enabled'))

argparser.add_argument('--validation_negative_rate', type=float, default=1.0,
                    help=('unobserved drug-disease pairs per positive in the '
                          'validation partition when split-specific sampling is enabled'))

argparser.add_argument('--test_negative_rate', type=float, default=1.0,
                    help=('unobserved drug-disease pairs per positive in the '
                          'test partition when split-specific sampling is enabled'))

argparser.add_argument('--in_dim', default=64, type=int, help='input dimension')

argparser.add_argument('--hidden_dim', default=128, type=int, help='hidden dimension')

argparser.add_argument('--out_dim', default=64, type=int, help='output dimension')

argparser.add_argument('--num_heads', default=4, type=int, help='number of attention heads')

argparser.add_argument('--relation_parameter_sharing', type=str, default='typed',
                    choices=['typed', 'shared'],
                    help=('typed uses relation-specific Q/K/V parameters; shared '
                          'uses one Q/K/V message layer for every relation'))

argparser.add_argument('--relation_fusion_mode', type=str,
                    default='hierarchical_gated',
                    choices=['hierarchical_gated', 'uniform'],
                    help=('hierarchical_gated retains type-aware core/auxiliary '
                          'gating; uniform averages all available relation messages'))

argparser.add_argument('--mediator_crosstalk', action='store_true',
                    help=('insert a sparse low-rank gene-to-phenotype/pathway '
                          'interaction stage between node-to-mediator and '
                          'mediator-to-node propagation'))
argparser.add_argument('--no_mediator_crosstalk',
                    dest='mediator_crosstalk', action='store_false',
                    help='disable the BioMosaic cross-mediator stage')
argparser.set_defaults(mediator_crosstalk=False)

argparser.add_argument('--crosstalk_rank', type=int, default=16,
                    help='low-rank dimension of cross-mediator attention')

argparser.add_argument('--crosstalk_heads', type=int, default=4,
                    help='number of cross-mediator attention heads')

argparser.add_argument('--crosstalk_topk', type=int, default=6,
                    help='maximum fixed candidate neighbours kept per mediator endpoint')

argparser.add_argument('--crosstalk_dropout', type=float, default=0.10,
                    help='dropout inside cross-mediator attention')

argparser.add_argument('--crosstalk_max_scale', type=float, default=0.20,
                    help='hard upper bound on the cross-mediator residual scale')

argparser.add_argument('--crosstalk_initial_scale', type=float, default=0.05,
                    help='initial cross-mediator residual scale')

argparser.add_argument('--biokg_pathway_reliability_gate', action='store_true',
                    help=('BioKG-only reliability gate for pathway-to-drug and '
                          'pathway-to-disease messages; combines real semantic '
                          'availability, pathway support degree and cross-side support'))

argparser.add_argument('--biokg_pathway_reliability_min', type=float, default=0.15,
                    help=('minimum BioKG pathway message reliability; only used '
                          'with --biokg_pathway_reliability_gate'))

argparser.add_argument('--biokg_pathway_gate_adjustment', type=float, default=0.25,
                    help=('maximum learned relative adjustment around the fixed '
                          'BioKG pathway reliability prior'))

argparser.add_argument('--biokg_gene_pathway_bridge', action='store_true',
                    help=('BioKG-only bidirectional gene-pathway mechanism bridge; '
                          'requires data/BioKG/gene-pathway.csv generated from '
                          'authoritative identifier and pathway mappings'))
argparser.add_argument('--no_biokg_gene_pathway_bridge',
                    dest='biokg_gene_pathway_bridge', action='store_false',
                    help='disable the BioKG UniProt--KEGG mechanism bridge')
argparser.set_defaults(biokg_gene_pathway_bridge=False)

argparser.add_argument('--biokg_gene_pathway_bridge_initial_weight', type=float,
                    default=0.05,
                    help=('initial gated residual weight for the BioKG '
                          'gene-pathway and pathway-gene message channels'))

argparser.add_argument('--dropout', default=0.2, type=float, help='dropout')

argparser.add_argument('--training_mode', type=str, default='full_graph_epoch',
                    choices=['full_graph_epoch', 'mini_batch'],
                    help=('full_graph_epoch encodes the graph once per epoch and scores '
                          'pairs in chunks; mini_batch preserves the original update schedule'))

argparser.add_argument('--dda_sampling_mode', type=str, default='shuffle',
                    choices=['shuffle', 'degree_entity_balanced',
                             'degree_entity_mixed'],
                    help=('degree_entity_balanced uses validation-independent '
                          'supporting-graph strata and entity frequencies to '
                          'reduce popularity bias in mini-batch training; '
                          'degree_entity_mixed interpolates uniform and balanced '
                          'sampling to limit over-correction'))

argparser.add_argument('--dda_balanced_fraction', type=float, default=0.5,
                    help=('balanced component of degree_entity_mixed sampling; '
                          '0 is uniform and 1 is fully balanced'))

argparser.add_argument('--dda_degree_balance_power', type=float, default=0.5,
                    help='inverse-frequency power for DDA supporting-degree strata')

argparser.add_argument('--dda_entity_balance_power', type=float, default=0.25,
                    help='inverse-frequency power for individual drug/disease sampling')

argparser.add_argument('--dda_sampling_weight_clip', type=float, default=3.0,
                    help='maximum up/down sampling weight ratio around one')

argparser.add_argument('--relation_dropout', default=0.15, type=float,
                    help='probability of dropping an entire relation message in each training layer')

argparser.add_argument('--relation_dropout_mode', type=str, default='paired_safe',
                    choices=['paired_safe', 'independent_legacy'],
                    help=('paired_safe shares one decision across forward/reverse relations '
                          'and keeps at least one core relation per target type'))

argparser.add_argument('--best_metric', type=str, default='AUC',
                    choices=['AUC', 'AUPR', 'AUC_AUPR', 'Mix'],
                    help='validation metric used for checkpointing and early stopping')

argparser.add_argument('--id_embedding_mode', type=str, default='drug_disease',
                    choices=['none', 'drug_disease', 'all'],
                    help='low-dimensional trainable identity residuals added to semantic features')

argparser.add_argument('--auxiliary_initial_weight', type=float, default=0.1,
                    help='initial sigmoid weight for protein/PPI auxiliary residuals')

argparser.add_argument('--bio_reconstruction_weight', type=float, default=0.1,
                    help='weight of non-DDA biological relation reconstruction loss')

argparser.add_argument('--bio_weight_schedule', type=str,
                    default='warmup_only',
                    choices=['warmup_only', 'warmup_cosine_decay'],
                    help=('warmup_only reproduces Paper3.1; warmup_cosine_decay '
                          'reduces auxiliary-task dominance after bio_decay_start'))

argparser.add_argument('--bio_decay_start', type=int, default=50,
                    help='first epoch of biological-loss cosine decay')

argparser.add_argument('--bio_decay_end', type=int, default=100,
                    help='last epoch of biological-loss cosine decay')

argparser.add_argument('--bio_final_weight', type=float, default=0.0,
                    help='biological reconstruction weight after decay')

argparser.add_argument('--bio_max_loss_share', type=float, default=0.0,
                    help=('maximum biological-loss share of total training loss; '
                          '0 disables the cap, Paper3.4 recommends 0.15'))

argparser.add_argument('--bio_relation_weights', type=str, default='',
                    help=("comma-separated relation weights such as "
                          "'disease-gene=1,disease-phenotype=1,drug-gene=0.5," 
                          "drug-phenotype=0'; empty assigns every relation 1"))

argparser.add_argument('--bio_relation_weighting', type=str, default='fixed',
                    choices=['fixed', 'adaptive_loss', 'quality_aware'],
                    help=('adaptive_loss emphasizes difficult relations; '
                          'quality_aware uses a bounded EMA of reconstruction '
                          'AUC so noisy relations remain active without '
                          'dominating the shared encoder'))

argparser.add_argument('--bio_relation_ema_decay', type=float, default=0.95,
                    help='EMA decay for adaptive biological relation difficulty')

argparser.add_argument('--bio_relation_weight_power', type=float, default=0.5,
                    help='power applied to normalized relation difficulty')

argparser.add_argument('--bio_relation_weight_min', type=float, default=0.5,
                    help='minimum adaptive multiplier on a base relation weight')

argparser.add_argument('--bio_relation_weight_max', type=float, default=1.75,
                    help='maximum adaptive multiplier on a base relation weight')

argparser.add_argument('--bio_reconstruction_mode', type=str, default='masked',
                    choices=['masked', 'visible_legacy'],
                    help=('masked hides sampled positive edges from every HGNN layer before '
                          'reconstructing them; visible_legacy reproduces the previous objective'))

argparser.add_argument('--bio_mask_rate', type=float, default=0.1,
                    help='maximum fraction of each biological relation masked per update')

argparser.add_argument('--bio_warmup_epochs', type=int, default=20,
                    help='linear warmup epochs for the biological reconstruction weight')

argparser.add_argument('--bio_edges_per_relation', type=int, default=256,
                    help='positive edges sampled per biological relation and DDA batch')

argparser.add_argument('--bio_negative_ratio', type=float, default=1.0,
                    help='negative-to-positive ratio for biological reconstruction')

argparser.add_argument('--bio_negative_strategy', type=str,
                    default='degree_matched',
                    choices=['uniform', 'degree_matched', 'mixed'],
                    help=('degree_matched samples corrupted destinations from the observed '
                          'destination distribution; mixed combines degree-matched '
                          'and uniform unlabeled pairs'))

argparser.add_argument('--bio_degree_matched_fraction', type=float, default=0.5,
                    help=('fraction of corrupted destinations drawn from the observed '
                          'degree distribution when bio_negative_strategy=mixed'))

argparser.add_argument('--bio_negative_strategy_overrides', type=str, default='',
                    help=("optional relation-specific strategies such as "
                          "'drug-phenotype=mixed'; supported values are "
                          "uniform, degree_matched and mixed"))

argparser.add_argument('--bio_pu_relations', type=str, default='',
                    help=("comma-separated relations whose unobserved pairs are "
                          "treated as lower-confidence unlabeled examples rather "
                          "than confirmed negatives"))

argparser.add_argument('--bio_unlabeled_weight', type=float, default=0.25,
                    help='negative BCE weight for PU-aware biological relations')

argparser.add_argument('--bio_pu_ranking_weight', type=float, default=0.5,
                    help=('pairwise positive-over-unlabeled ranking weight for '
                          'PU-aware biological relations'))

argparser.add_argument('--bio_pu_margin', type=float, default=0.25,
                    help='logit margin used by PU-aware biological ranking loss')

argparser.add_argument('--bio_relation_set', type=str, default='nonredundant',
                    choices=['nonredundant', 'all'],
                    help=('nonredundant avoids reconstructing projected drug/disease-gene '
                          'edges twice when explicit protein relations are present'))

argparser.add_argument('--bio_decoder', type=str, default='distmult',
                    choices=['distmult', 'bilinear', 'hybrid'],
                    help=('relation-specific decoder for biological reconstruction; '
                          'hybrid combines an asymmetric bilinear term with a '
                          'relation-specific nonlinear interaction MLP'))

argparser.add_argument('--bio_decoder_overrides', type=str, default='',
                    help=("optional relation-specific decoders such as "
                          "'drug-phenotype=hybrid'"))

argparser.add_argument('--bio_decoder_dropout', type=float, default=0.1,
                    help='dropout inside hybrid biological relation decoders')

argparser.add_argument('--threshold_metric', type=str, default='MCC',
                    choices=['fixed', 'MCC', 'F1', 'Youden'],
                    help='validation-only objective for calibrating the classification threshold')

argparser.add_argument('--threshold_calibration', type=str, default='bootstrap',
                    choices=['point', 'bootstrap'],
                    help=('point uses one validation optimum; bootstrap uses the median optimum '
                          'over stratified validation resamples for the final checkpoint'))

argparser.add_argument('--threshold_bootstraps', type=int, default=100,
                    help='number of stratified resamples used by bootstrap threshold calibration')

argparser.add_argument('--loss_type', type=str, default='bce',
                    choices=['bce', 'focal'],
                    help='stable logit-space binary loss')

argparser.add_argument('--focal_gamma', type=float, default=2.0,
                    help='focusing parameter used when --loss_type focal')

argparser.add_argument('--label_smoothing', type=float, default=0.0,
                    help='binary target smoothing used only for DDA training')

argparser.add_argument('--dda_positive_loss_weight', type=float, default=1.0,
                    help=('relative DDA classification-loss weight of each '
                          'positive example; use the training negative ratio '
                          'to expose more negatives without suppressing recall'))

argparser.add_argument('--ranking_loss_weight', type=float, default=0.0,
                    help='weight of the batchwise positive-vs-negative logistic ranking loss')

argparser.add_argument('--ranking_pairs', type=int, default=4096,
                    help='maximum positive-negative logit pairs sampled per DDA update')

argparser.add_argument('--ranking_mode', type=str, default='random',
                    choices=['random', 'hard_topk'],
                    help=('random reproduces Paper3.4; hard_topk optimizes the most '
                          'violating positive-negative pairs'))

argparser.add_argument('--ranking_margin', type=float, default=0.0,
                    help='soft ranking margin used by hard_topk')

argparser.add_argument('--dda_hard_negative_fraction', type=float, default=0.0,
                    help=('fraction of training negatives dynamically replaced by '
                          'model-mined negatives; validation/test pairs never change'))

argparser.add_argument('--dda_hard_negative_candidates', type=int, default=16,
                    help='candidate corruptions scored for every mined hard negative')

argparser.add_argument('--dda_hard_negative_warmup', type=int, default=10,
                    help='epochs before dynamic DDA hard-negative replacement starts')

argparser.add_argument('--dda_graph_hard_fraction', type=float, default=0.5,
                    help=('fraction of candidate corruptions drawn from two-hop '
                          'gene/phenotype/protein support neighborhoods'))

argparser.add_argument('--dda_graph_pool_cap', type=int, default=256,
                    help=('maximum opposite-type candidates contributed by one '
                          'supporting mediator when building two-hop pools'))

argparser.add_argument('--dda_degree_match_strength', type=float, default=0.0,
                    help=('penalty applied during hard-negative selection for '
                          'log-degree mismatch with the positive anchor'))

argparser.add_argument('--entity_bias_scale', type=float, default=1.0,
                    help='fixed scale applied to drug/disease identity biases in the predictor')

argparser.add_argument('--checkpoint_smoothing_window', type=int, default=1,
                    help=('trailing validation-score window used to stabilize early stopping; '
                          'Paper3.3 can still save checkpoints by the unsmoothed score'))

argparser.add_argument('--checkpoint_selection_mode', type=str, default='raw',
                    choices=['raw', 'smoothed_current'],
                    help=('raw saves the epoch with the best current validation score while '
                          'using the smoothed score only for patience; smoothed_current '
                          'reproduces the Paper3.2 checkpoint behavior'))

argparser.add_argument('--checkpoint_top_k', type=int, default=1,
                    help=('retain the top-k joint validation checkpoints for a separate '
                          'diagnostic probability ensemble; formal AUC/AUPR reporting '
                          'still uses the single validation maxima'))

argparser.add_argument('--checkpoint_weight_average', type=str, default='none',
                    choices=['none', 'topk_joint'],
                    help=('topk_joint builds a validation-selected parameter-space '
                          'average as a separately reported diagnostic checkpoint'))

argparser.add_argument('--checkpoint_average_temperature', type=float, default=0.01,
                    help=('softmax temperature for top-k checkpoint averaging; '
                          '0 uses uniform weights'))

argparser.add_argument('--primary_checkpoint', type=str, default='joint',
                    choices=['joint', 'peak_weight_average'],
                    help=('pre-registered primary checkpoint family for aggregate '
                          'metrics; independent validation AUC/AUPR maxima remain '
                          'reported as an audit'))

argparser.add_argument('--degree_feature_mode', type=str, default='none',
                    choices=['none', 'supporting_relations',
                             'supporting_relation_buckets',
                             'supporting_relation_hybrid'],
                    help=('supporting_relations adds continuous log-scaled degrees; '
                          'supporting_relation_buckets uses explicit 0, 1-2, 3-10, '
                          '11-50 and >50 bins; supporting_relation_hybrid combines '
                          'both encodings and a semantic-missing indicator; all '
                          'exclude DDA edges'))

argparser.add_argument('--degree_feature_scale', type=float, default=0.25,
                    help='fixed residual scale for supporting-relation degree features')

argparser.add_argument('--degree_feature_gate', action='store_true',
                    help=('learn a node-wise semantic/support gate for degree residuals; '
                          'recommended with supporting_relation_hybrid'))

argparser.add_argument('--fold_ids', type=str, default='all',
                    help=("folds to train, for example '5,9,10'; 'all' runs every fold. "
                          'Paper3.3 reseeds each fold independently for comparable ablations'))

argparser.add_argument('--probability_calibration', type=str, default='none',
                    choices=['none', 'platt'],
                    help='validation-only monotone probability calibration applied after checkpointing')

argparser.add_argument('--platt_l2', type=float, default=1e-3,
                    help='L2 regularization for validation-only Platt calibration parameters')

argparser.add_argument('--lr_patience', type=int, default=5,
                    help='epochs without validation improvement before reducing learning rate')

argparser.add_argument('--lr_factor', type=float, default=0.5,
                    help='multiplicative learning-rate reduction factor')

argparser.add_argument('--min_lr', type=float, default=1e-6,
                    help='minimum learning rate')

argparser.add_argument('--scheduler', type=str, default='plateau',
                    choices=['plateau', 'cosine', 'none'],
                    help='learning-rate schedule')

argparser.add_argument('--cosine_t_max', type=int, default=0,
                    help='cosine schedule length; 0 uses the configured maximum epochs')

argparser.add_argument('--lr_min_delta', type=float, default=1e-4,
                    help='absolute validation improvement required by the plateau scheduler')

argparser.add_argument('--early_stop_min_delta', type=float, default=2e-4,
                    help='absolute validation improvement required to reset early stopping')

argparser.add_argument('--min_epochs', type=int, default=50,
                    help='minimum epochs before early stopping is allowed')

argparser.add_argument('--run_name', type=str, default='paper39_manual_seed1234',
                    help='subdirectory name used to isolate experiment logs')

args = argparser.parse_args()
