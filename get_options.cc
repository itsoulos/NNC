# include <unistd.h>
#include <get_options.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cerrno>
QString grammar_weights="standard";
int grammar_hidden_bound=10, grammar_output_bound=10, grammar_bias_bound=10, grammar_decimals=2;
QString saturation_method="none";
QString output_mode="scalar";
QString onehot_local="none", onehot_local_target="all";
int onehot_local_budget=100, onehot_local_interval=100;
double onehot_local_lr=0.01;
QString onehot_encoding="adaptive";
int onehot_encoding_max_decimals=8, onehot_encoding_min_decimals=1;
double l2_output_alpha=0;
bool fitness_cache=false;
double saturation_lambda=0.01, saturation_f=5.0, saturation_ratio=0.5, l2_alpha=0.0;
static double numeric(const char* s) { char* end=nullptr; errno=0; double v=strtod(s,&end); if(errno || end==s || *end || !std::isfinite(v)) { fprintf(stderr,"Invalid numeric option: %s\n",s); exit(1); } return v; }
# include <getopt.h>
# include <string.h>
# include <stdio.h>
# include <stdlib.h>
# include <get_options.h>
int random_seed=1;
QString fitness_metric="sse";
int genome_count=500;
int genome_length=200;
double selection_rate=0.10;
double mutation_rate=0.05;
QString  train_file="";
QString  test_file="";
QString  output_file="";
QString  kind="neural";
int	generations=500;
int localSearchGenerations=50;
int localSearchChromosomes=20;
const char *short_options="hp:o:d:g:c:l:s:m:p:t:r:k:n:";

void	print_usage()
{
	printf("\t-h	Print this help screen.\n"
			"\t-p	Specify problem file.\n"
			"\t-c	Specify population size.\n"
			"\t-l	Specify genome length.\n"
			"\t-s	Specify selection rate.\n"
			"\t-m	Specify	mutation  rate.\n"
			"\t-r	Specify	random seed.\n"
            "\t-k	Specify kind of the network.(neural,ode,pde,sode,kdv)\n"
            "\t-o   Specify plot file.\n"
			"\t-n	Specify maximum number of generations.\n"
            "\t-g   Specify local search generations\n"
            "\t-d   Specify local search chromosomes\n"
			"\t-t	Specify test  file.\n");
        printf("--output-mode scalar|onehot (classification only)\n");
        printf("--saturation-method none|dsp|selective --saturation-lambda 0.01 --saturation-f 5 --saturation-ratio 0.5 --l2-alpha 0\n");
        printf("--fitness sse|mse|cross_entropy|macro_f1 (cross_entropy requires onehot)\n--l2-output-alpha 0 --fitness-cache yes|no\n");
        printf("--onehot-local none|adam --onehot-local-budget 100 --onehot-local-interval 100 --onehot-local-lr 0.01 --onehot-local-target all|output|hidden\n");
        printf("--grammar-weights standard|bounded --grammar-hidden-bound 10 --grammar-output-bound 10 --grammar-bias-bound 10 --grammar-decimals 2\n");
        printf("--onehot-encoding adaptive|fixed --onehot-encoding-max-decimals 8 --onehot-encoding-min-decimals 1\n");
        exit(EXIT_SUCCESS);
}

void	parse_cmd_line(int argc,char **argv)
{
    static struct option long_options[] = {
        {"fitness",required_argument,0,1001}, {"help",no_argument,0,'h'}, {"train",required_argument,0,'p'},
        {"test",required_argument,0,'t'}, {"population",required_argument,0,'c'},
        {"genome-length",required_argument,0,'l'},
        {"selection-rate",required_argument,0,'s'},
        {"mutation-rate",required_argument,0,'m'}, {"seed",required_argument,0,'r'},
        {"mode",required_argument,0,'k'}, {"output",required_argument,0,'o'},
        {"generations",required_argument,0,'n'},
        {"local-search-generations",required_argument,0,'g'},
        {"local-search-chromosomes",required_argument,0,'d'},
        {"saturation-method",required_argument,0,1002},
        {"saturation-lambda",required_argument,0,1003},
        {"saturation-f",required_argument,0,1004},
        {"saturation-ratio",required_argument,0,1005},
        {"l2-alpha",required_argument,0,1006},
        {"output-mode",required_argument,0,1007},
        {"l2-output-alpha",required_argument,0,1008},
        {"fitness-cache",required_argument,0,1009},
        {"onehot-local",required_argument,0,1010},
        {"onehot-local-budget",required_argument,0,1011},
        {"onehot-local-interval",required_argument,0,1012},
        {"onehot-local-lr",required_argument,0,1013},
        {"onehot-local-target",required_argument,0,1014},
        {"grammar-weights",required_argument,0,1018},
        {"grammar-hidden-bound",required_argument,0,1019},
        {"grammar-output-bound",required_argument,0,1020},
        {"grammar-bias-bound",required_argument,0,1021},
        {"grammar-decimals",required_argument,0,1022},
        {"onehot-encoding",required_argument,0,1015},
        {"onehot-encoding-max-decimals",required_argument,0,1016},
        {"onehot-encoding-min-decimals",required_argument,0,1017},
        {0,0,0,0}
    };
	int next_option;

	do
	{
              next_option=getopt_long(argc,argv,short_options,long_options,NULL);
	      switch(next_option)
	      {
              case 1018: grammar_weights=optarg; break;
              case 1019: case 1020: case 1021: case 1022: {
                double v=numeric(optarg); if(v<1 || v>(next_option==1022?6:100) || floor(v)!=v) {fprintf(stderr,"Invalid grammar bound or decimals\n");exit(1);}
                if(next_option==1019) grammar_hidden_bound=int(v); else if(next_option==1020) grammar_output_bound=int(v); else if(next_option==1021) grammar_bias_bound=int(v); else grammar_decimals=int(v); break; }
              case 1015: onehot_encoding=optarg; break;
              case 1016: case 1017: { double v=numeric(optarg); if(v<1 || v>8 || floor(v)!=v) { fprintf(stderr,"Invalid encoding decimals\n"); exit(1); } if(next_option==1016) onehot_encoding_max_decimals=int(v); else onehot_encoding_min_decimals=int(v); break; }
              case 1010: onehot_local=optarg; break;
              case 1011: { double v=numeric(optarg); if(v<1 || v>100000 || floor(v)!=v) exit(1); onehot_local_budget=int(v); break; }
              case 1012: { double v=numeric(optarg); if(v<1 || v>100000 || floor(v)!=v) exit(1); onehot_local_interval=int(v); break; }
              case 1014: onehot_local_target=optarg; break;
              case 1013: onehot_local_lr=numeric(optarg); break;
              case 1001: fitness_metric=optarg; break;
              case 1002: saturation_method=optarg; break;
              case 1003: saturation_lambda=numeric(optarg); break;
              case 1004: saturation_f=numeric(optarg); break;
              case 1005: saturation_ratio=numeric(optarg); break;
              case 1008: l2_output_alpha=numeric(optarg); break;
              case 1009: if(strcmp(optarg,"yes")==0) fitness_cache=true; else if(strcmp(optarg,"no")==0) fitness_cache=false; else { fprintf(stderr,"Invalid fitness-cache\n"); exit(1); } break;
              case 1007: output_mode=optarg; break;
              case 1006: l2_alpha=numeric(optarg); break;
		      case 'c':
			      genome_count=atoi(optarg);
			      break;
		      case 'l':
			      genome_length=atoi(optarg);
			      break;
		      case 's':
			      selection_rate=atof(optarg);
			      break;
		      case 'm':
			      mutation_rate=atof(optarg);
			      break;
		      case 'p':
              train_file=optarg;
			      break;
          case 'd':
              localSearchChromosomes=atoi(optarg);
              break;
          case 'g':
              localSearchGenerations=atoi(optarg);
              break;
		      case 't':
              test_file=optarg;
			      break;
		      case 'r':
			      random_seed=atoi(optarg);
			      break;
		      case 'o':
                output_file=optarg;
				break;
		      case 'k':
                kind=optarg;
			      break;
		      case 'n':
			      generations = atoi(optarg);
			      break;
		      case 'h':
			      print_usage();
			      exit(0);
			      break;
		      case -1:
			      break;
		      case '?':
			      print_usage();
			      exit(1);
			      break;
		      default:
			      print_usage();
			      exit(1);
			      break;
	      }
	}while(next_option!=-1);
    if((grammar_weights!="standard" && grammar_weights!="bounded") || (grammar_weights=="bounded" && (kind!="neural" || output_mode!="onehot"))) {fprintf(stderr,"Bounded grammar currently requires neural onehot mode\n");exit(1);}
    if((onehot_encoding!="adaptive" && onehot_encoding!="fixed") || onehot_encoding_min_decimals>onehot_encoding_max_decimals) { fprintf(stderr,"Invalid encoding options\n"); exit(1); }
    if(onehot_local_target!="all" && onehot_local_target!="output" && onehot_local_target!="hidden") { fprintf(stderr,"Invalid onehot local target\n"); exit(1); }
    if((onehot_local!="none" && onehot_local!="adam") || (onehot_local!="none" && output_mode!="onehot") || onehot_local_lr<=0) { fprintf(stderr,"Invalid onehot local options\n"); exit(1); }
    if(l2_output_alpha<0 || (kind!="neural" && (l2_output_alpha>0 || fitness_cache || fitness_metric=="mse" || fitness_metric=="cross_entropy")) || (fitness_metric=="cross_entropy" && output_mode!="onehot")) { fprintf(stderr,"Invalid loss or regularization options\n"); exit(1); }
    if ((output_mode!="scalar" && output_mode!="onehot") || (output_mode=="onehot" && kind!="neural")) { fprintf(stderr,"Invalid output mode\n"); exit(1); }
    if ((saturation_method!="none" && saturation_method!="dsp" && saturation_method!="selective") || saturation_lambda<0 || saturation_f<=0 || saturation_ratio<0 || saturation_ratio>1 || l2_alpha<0 || (kind!="neural" && (saturation_method!="none" || l2_alpha>0))) { fprintf(stderr,"Invalid saturation options (neural mode only)\n"); exit(1); }
}
