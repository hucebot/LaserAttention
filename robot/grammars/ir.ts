interface InformationRetrieval {
    chain_of_thought: string;
    class: Class;
    tasks: Task[]
  }

  enum Class{
    confirmation="confirmation",
    prediction="prediction",
    correction="correction"
  }

  enum Action{
    grasp="grasp",
    contact="contact",
    reach="reach",
    push="push",
    give="give"
  }

  enum EndEffector{
    left_hand="left_hand",
    right_hand="right_hand",
    left_foot="left_foot",
    right_foot="right_foot"
  }

  interface Task {
    end_effector: EndEffector;
    action: Action;
    objects: string[];
  }
