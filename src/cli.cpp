#include "skygrid/world.hpp"
#include <iostream>
#include <string>
int main(int argc,char** argv){
    unsigned seed=argc>1?static_cast<unsigned>(std::stoul(argv[1])):42;
    sky::World world(seed);
    world.print(std::cout);
    while(world.snapshot().outcome==sky::Outcome::Running){
        world.step();
        if(world.snapshot().tick%50==0||world.snapshot().outcome!=sky::Outcome::Running)world.print(std::cout);
    }
    return 0;
}
