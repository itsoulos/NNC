# include <unistd.h>
#include <get_options.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cerrno>
QString saturation_method="none";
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
        printf("--saturation-method none|dsp|selective --saturation-lambda 0.01 --saturation-f 5 --saturation-ratio 0.5 --l2-alpha 0\n");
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
        {0,0,0,0}
    };
	int next_option;

	do
	{
              next_option=getopt_long(argc,argv,short_options,long_options,NULL);
	      switch(next_option)
	      {
              case 1001: fitness_metric=optarg; break;
              case 1002: saturation_method=optarg; break;
              case 1003: saturation_lambda=numeric(optarg); break;
              case 1004: saturation_f=numeric(optarg); break;
              case 1005: saturation_ratio=numeric(optarg); break;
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
    if ((saturation_method!="none" && saturation_method!="dsp" && saturation_method!="selective") || saturation_lambda<0 || saturation_f<=0 || saturation_ratio<0 || saturation_ratio>1 || l2_alpha<0 || (kind!="neural" && (saturation_method!="none" || l2_alpha>0))) { fprintf(stderr,"Invalid saturation options (neural mode only)\n"); exit(1); }
}
