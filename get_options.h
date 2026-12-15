# ifndef __GETOPTIONS__H
# define __GETOPTIONS__H
# include <QString>
extern void print_usage();
extern int random_seed;
extern QString fitness_metric;
extern int genome_count;
extern int genome_length;
extern double selection_rate;
extern double mutation_rate;
extern  QString   train_file;
extern  QString    test_file;
extern  void	parse_cmd_line(int argc,char **argv);
extern	QString  kind;//neural, ode, pde, sode, kdv
extern	int 	generations;
extern  QString  output_file;
extern int localSearchGenerations;
extern int localSearchChromosomes;
extern QString saturation_method, output_mode;
extern double l2_output_alpha;
extern bool fitness_cache;
extern double saturation_lambda, saturation_f, saturation_ratio, l2_alpha;
extern QString onehot_local, onehot_local_target;
extern int onehot_local_budget, onehot_local_interval;
extern double onehot_local_lr;
extern QString grammar_weights;
extern int grammar_hidden_bound, grammar_output_bound, grammar_bias_bound, grammar_decimals;
# endif

extern QString onehot_encoding;
extern int onehot_encoding_max_decimals, onehot_encoding_min_decimals;
